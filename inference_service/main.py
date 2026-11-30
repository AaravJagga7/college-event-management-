"""
RVCE Event Intelligence inference service.

  POST /predict/attendance   POST /predict/budget   POST /predict/room   (X-API-Key)
  POST /feedback   POST /reload   GET /model-info                        (X-API-Key)
  GET  /health     GET /ready     GET /metrics                           (open)

Models: ClearML `production` tag at startup + /reload, local cache fallback.
Every prediction: structlog JSON line + row in the SQLite prediction store + Prometheus metrics.
"""

import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Optional

import structlog
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from inference_service import metrics as M
from inference_service.features import booking_features, for_model, input_hash
from inference_service.logging_config import configure_logging, get_logger
from inference_service.model_store import ModelNotLoaded, ModelStore
from inference_service.schemas import (AttendanceResponse, BookingRequest, BudgetRequest, BudgetResponse, ErrorResponse,
                                       EventAssignmentRequest, EventAssignmentResponse, FacultyAllocationRequest, FacultyAllocationResponse,
                                       FeedbackRequest, ModelInfo,
                                       ModelRef, RoomRequest, RoomResponse)
from inference_service.settings import Settings, get_settings
from inference_service.store import PredictionStore

configure_logging(os.getenv("LOG_LEVEL", "INFO"))
log = get_logger()


def create_app(settings: Optional[Settings] = None, model_store: Optional[ModelStore] = None) -> FastAPI:
    settings = settings or get_settings()
    store = model_store or ModelStore(settings.model_names, settings.model_cache_dir, settings.clearml_project,
                                      settings.production_tag, use_clearml=settings.load_from_clearml,
                                      shadow_tag=settings.shadow_tag or None)
    predictions = PredictionStore(settings.prediction_db)
    faculty_service = {}

    def get_faculty_service():
        if "svc" not in faculty_service:
            from inference_service.faculty import FacultyService
            faculty_service["svc"] = FacultyService(settings.faculty_data_dir, predictions)
        return faculty_service["svc"]

    def refresh_model_metrics() -> None:
        info = store.info()
        M.set_model_info(info)
        M.set_shadow_info(store.shadow_info())
        for key, i in info.items():
            M.MODEL_LOADED_AT.labels(model=key).set(datetime.fromisoformat(i["loaded_at"]).timestamp())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        result = store.load()
        refresh_model_metrics()
        log.info("models_loaded", **result)
        yield

    app = FastAPI(title="RVCE Event Intelligence Inference", version=settings.service_version, lifespan=lifespan)
    app.state.store, app.state.predictions, app.state.settings = store, predictions, settings

    # -- auth ----------------------------------------------------------------------
    def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
        if not settings.api_keys:
            raise HTTPException(status_code=503, detail="no API keys configured (set INFERENCE_API_KEYS)")
        if x_api_key not in settings.api_keys:
            raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")

    # -- middleware: request id, structlog context, metrics ------------------------------
    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        route = request.url.path
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(request_id=request_id, endpoint=route, method=request.method)
        request.state.request_id = request_id
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            M.ERRORS.labels(endpoint=route, error_type="unhandled").inc()
            log.exception("unhandled_error")
            response = JSONResponse(status_code=500, content=ErrorResponse(
                request_id=request_id, error="internal_error").model_dump())
        elapsed = time.perf_counter() - t0
        if route != "/metrics":
            M.REQUESTS.labels(endpoint=route, method=request.method, status=str(response.status_code)).inc()
            M.LATENCY.labels(endpoint=route).observe(elapsed)
            log.info("request", status=response.status_code, latency_ms=round(elapsed * 1000, 3))
        response.headers["X-Request-ID"] = request_id
        return response

    # -- error handling -------------------------------------------------------------
    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        M.ERRORS.labels(endpoint=request.url.path, error_type="validation").inc()
        return JSONResponse(status_code=422, content=ErrorResponse(
            request_id=request.state.request_id, error="validation_error",
            detail=json.loads(json.dumps(exc.errors(), default=str))).model_dump())

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        M.ERRORS.labels(endpoint=request.url.path, error_type=f"http_{exc.status_code}").inc()
        return JSONResponse(status_code=exc.status_code, content=ErrorResponse(
            request_id=request.state.request_id, error=str(exc.detail)).model_dump())

    @app.exception_handler(ModelNotLoaded)
    async def not_loaded(request: Request, exc: ModelNotLoaded):
        M.ERRORS.labels(endpoint=request.url.path, error_type="model_not_loaded").inc()
        return JSONResponse(status_code=503, content=ErrorResponse(
            request_id=request.state.request_id, error="model_not_loaded", detail=str(exc)).model_dump())

    # -- prediction helper ---------------------------------------------------------------
    def score_shadow(request_id: str, key: str, features, output_fn) -> None:
        """Background task: the challenger scores the same request; logged only, never returned."""
        model, info = store.get_shadow(key)
        if model is None:
            return
        t0 = time.perf_counter()
        status, value = "ok", None
        try:
            value = output_fn(model, for_model(model, features))
        except Exception as exc:
            status = "error"
            log.warning("shadow_prediction_failed", model=key, challenger_id=info["model_id"], error=str(exc))
        latency_ms = (time.perf_counter() - t0) * 1000
        predictions.add_shadow({"request_id": request_id, "model": key, "challenger_id": info["model_id"],
                                "ts": datetime.now(timezone.utc).isoformat(), "prediction": value,
                                "latency_ms": latency_ms, "status": status})
        M.SHADOW_PREDICTIONS.labels(model=key, status=status).inc()
        log.info("shadow_prediction", model=key, request_id=request_id, challenger_id=info["model_id"],
                 prediction=value, latency_ms=round(latency_ms, 3), status=status)

    def predict(request: Request, key: str, payload: dict, features, output_fn,
                background: Optional[BackgroundTasks] = None):
        model, info = store.get(key)
        t0 = time.perf_counter()
        status, value = "ok", None
        try:
            value = output_fn(model, for_model(model, features))
        except Exception as exc:
            status = "error"
            M.ERRORS.labels(endpoint=request.url.path, error_type="prediction").inc()
            log.error("prediction_failed", model=key, error=str(exc))
            raise HTTPException(status_code=422, detail=f"prediction failed: {exc}")
        finally:
            latency_ms = (time.perf_counter() - t0) * 1000
            ihash = input_hash(payload)
            predictions.add_prediction({
                "request_id": request.state.request_id, "model": key, "ts": datetime.now(timezone.utc).isoformat(),
                "endpoint": request.url.path, "model_name": info["name"], "model_id": info["model_id"],
                "model_source": info["source"], "lakefs_commit": info.get("lakefs_commit"), "input_hash": ihash,
                "features": features.iloc[0].to_dict(), "prediction": value, "latency_ms": latency_ms, "status": status})
            log.info("prediction", model=key, model_name=info["name"], model_version=info["model_id"],
                     model_source=info["source"], input_hash=ihash, prediction=value,
                     latency_ms=round(latency_ms, 3), status=status)
        M.PREDICTIONS.labels(model=key).inc()
        M.PREDICTION_VALUE.labels(model=key).observe(value)
        if background is not None:
            background.add_task(score_shadow, request.state.request_id, key, features.copy(), output_fn)
        return value, ModelRef(name=info["name"], model_id=info["model_id"], source=info["source"],
                               lakefs_commit=info.get("lakefs_commit"))

    def registrations_for(request: Request, req: BudgetRequest, features):
        if req.expected_registrations is not None:
            return float(req.expected_registrations), "provided"
        value, _ = predict(request, "attendance", req.model_dump(mode="json"), features,
                           lambda m, X: max(0.0, float(m.predict(X)[0])))
        return value, "predicted"

    # -- endpoints ----------------------------------------------------------------------------
    @app.post("/predict/attendance", response_model=AttendanceResponse, dependencies=[Depends(require_api_key)])
    def predict_attendance(req: BookingRequest, request: Request, background: BackgroundTasks):
        features = booking_features(req)
        value, ref = predict(request, "attendance", req.model_dump(mode="json"), features,
                             lambda m, X: max(0.0, float(m.predict(X)[0])), background)
        return AttendanceResponse(request_id=request.state.request_id, predicted_registrations=round(value, 1), model=ref)

    @app.post("/predict/budget", response_model=BudgetResponse, dependencies=[Depends(require_api_key)])
    def predict_budget(req: BudgetRequest, request: Request, background: BackgroundTasks):
        features = booking_features(req)
        regs, source = registrations_for(request, req, features)
        value, ref = predict(request, "budget", req.model_dump(mode="json"), features.assign(TARGET_registers=regs),
                             lambda m, X: max(0.0, float(m.predict(X)[0])), background)
        return BudgetResponse(request_id=request.state.request_id, predicted_budget_inr=round(value, 2),
                              registrations_used=regs, registrations_source=source, model=ref)

    @app.post("/predict/room", response_model=RoomResponse, dependencies=[Depends(require_api_key)])
    def predict_room(req: RoomRequest, request: Request, background: BackgroundTasks):
        features = booking_features(req)
        regs, source = registrations_for(request, req, features)
        fill = regs / req.room_capacity
        value, ref = predict(request, "room", req.model_dump(mode="json"), features.assign(fill_ratio=fill),
                             lambda m, X: float(m.predict_proba(X)[0, 1]), background)
        return RoomResponse(request_id=request.state.request_id, approval_probability=round(value, 4),
                            decision="ACCEPT" if value >= 0.5 else "REJECT", fill_ratio=round(fill, 4),
                            registrations_source=source, model=ref)

    @app.post("/allocate/faculty", response_model=FacultyAllocationResponse, dependencies=[Depends(require_api_key)])
    def allocate_faculty(req: FacultyAllocationRequest, request: Request):
        """Rank the faculty of the event's own department (clash/capacity excluded); assign + queue a notification."""
        svc = get_faculty_service()
        if req.department not in svc.departments:
            raise HTTPException(status_code=422, detail=f"unknown department {req.department!r}; valid: {svc.departments}")
        model, info = store.get("faculty")
        t0 = time.perf_counter()
        res = svc.allocate(req, model, info, request.state.request_id)
        latency_ms = (time.perf_counter() - t0) * 1000
        outcome = "assigned" if res["assigned"] else ("no_available_faculty" if not res["candidates_considered"] else "ranked")
        M.FACULTY_ALLOCATIONS.labels(department=req.department, outcome=outcome).inc()
        M.PREDICTIONS.labels(model="faculty").inc()
        if res["assigned"]:
            M.PREDICTION_VALUE.labels(model="faculty").observe(res["assigned"]["score"])
        if res["notification"]:
            M.NOTIFICATIONS.labels(channel="email").inc()
        log.info("faculty_allocation", model="faculty", model_name=info["name"], model_version=info["model_id"],
                 department=req.department, outcome=outcome, faculty_id=(res["assigned"] or {}).get("faculty_id"),
                 candidates=res["candidates_considered"], excluded=len(res["excluded"]),
                 notification_id=(res["notification"] or {}).get("id"), latency_ms=round(latency_ms, 3))
        if not res["candidates_considered"]:
            raise HTTPException(status_code=409, detail={"error": "no available faculty in department", "excluded": res["excluded"]})
        return FacultyAllocationResponse(request_id=request.state.request_id, model=ModelRef(
            name=info["name"], model_id=info["model_id"], source=info["source"], lakefs_commit=info.get("lakefs_commit")), **res)

    @app.post("/assign/event", response_model=EventAssignmentResponse, dependencies=[Depends(require_api_key)])
    def assign_event(req: EventAssignmentRequest, request: Request):
        """College event / conference -> department (router model, or caller override) -> team of that department's
        teachers by role (faculty ranker) -> notifications queued for each assigned teacher."""
        import pandas as pd
        from faculty_allocation import event_router
        from inference_service.faculty import assign_team
        svc = get_faculty_service()
        router, rinfo = store.get("router")
        top = event_router.predict_top(router, pd.DataFrame([{"title": req.title, "description": req.description,
                                                               "format": req.format.value, "sponsor": req.sponsor}]), 3)[0]
        routing = {"predicted": top, "min_confidence": settings.router_min_confidence}
        if req.department:
            if req.department not in svc.departments:
                raise HTTPException(status_code=422, detail=f"unknown department {req.department!r}; valid: {svc.departments}")
            department, routing["source"] = req.department, "override"
            routing["agrees_with_router"] = top[0]["department"] == req.department
        elif top[0]["probability"] >= settings.router_min_confidence:
            department, routing["source"] = top[0]["department"], "router"
        else:
            M.EVENT_ROUTING.labels(department="ambiguous", source="router").inc()
            raise HTTPException(status_code=422, detail={"error": "router not confident: pass `department`",
                                                         "candidates": top})
        ranker, finfo = store.get("faculty")
        res = assign_team(svc, req, ranker, finfo, department, request.state.request_id)
        M.EVENT_ROUTING.labels(department=department, source=routing["source"]).inc()
        for m in res["team"]:
            M.EVENT_ROLES.labels(role=m["role"]).inc()
        if res["notifications"]:
            M.NOTIFICATIONS.labels(channel="email").inc(len(res["notifications"]))
        log.info("event_assignment", model="router", model_version=rinfo["model_id"], department=department,
                 routing_source=routing["source"], confidence=top[0]["probability"], event_format=req.format.value,
                 team=[(m["role"], m["faculty_id"]) for m in res["team"]], unfilled=res["unfilled"])
        if not res["team"]:
            raise HTTPException(status_code=409, detail={"error": "no available teachers in department", "unfilled": res["unfilled"]})
        ref = lambda i: ModelRef(name=i["name"], model_id=i["model_id"], source=i["source"], lakefs_commit=i.get("lakefs_commit"))  # noqa: E731
        return EventAssignmentResponse(request_id=request.state.request_id, routing=routing, department=department,
                                       team=res["team"], unfilled_roles=res["unfilled"], excluded=res["excluded"],
                                       notifications=res["notifications"], models={"router": ref(rinfo), "ranker": ref(finfo)})

    @app.get("/allocate/notifications", dependencies=[Depends(require_api_key)])
    def list_notifications(status: Optional[str] = None, limit: int = 50):
        """Notification outbox (queued / sent / failed). Sending: scripts/faculty/send_notifications.py."""
        return {"notifications": predictions.notifications(status, min(limit, 500))}

    @app.post("/allocate/notifications/dispatch", dependencies=[Depends(require_api_key)])
    def dispatch_notifications(limit: int = 50):
        """Send queued notifications via SMTP (only if NOTIFY_SMTP_HOST is configured; otherwise nothing is sent)."""
        from inference_service.notify import dispatch
        res = dispatch(predictions, min(limit, 500))
        log.info("notifications_dispatch", **{k: v for k, v in res.items() if k != "detail"})
        return res

    @app.get("/allocate/departments", dependencies=[Depends(require_api_key)])
    def list_departments():
        svc = get_faculty_service()
        return {"departments": {d: len(f) for d, f in svc.state.by_dept.items()}}

    @app.post("/feedback", dependencies=[Depends(require_api_key)])
    def feedback(fb: FeedbackRequest, request: Request):
        if not predictions.add_ground_truth(fb.request_id, fb.model, fb.actual, datetime.now(timezone.utc).isoformat()):
            raise HTTPException(status_code=404, detail=f"no '{fb.model}' prediction with request_id {fb.request_id}")
        log.info("ground_truth", model=fb.model, ground_truth_for=fb.request_id, actual=fb.actual)
        return {"status": "recorded", "request_id": fb.request_id, "model": fb.model}

    @app.post("/reload", dependencies=[Depends(require_api_key)])
    def reload_models():
        result = store.load()
        refresh_model_metrics()
        log.info("models_reloaded", **result)
        return {"status": "reloaded" if not result["errors"] else "partial", **result, "models": store.info()}

    @app.get("/model-info", response_model=ModelInfo, dependencies=[Depends(require_api_key)])
    def model_info():
        shadow = store.shadow_info()
        for key, i in shadow.items():
            i["live_comparison"] = predictions.shadow_comparison(key, i["model_id"])
        return ModelInfo(models=store.info(), shadow=shadow)

    @app.get("/health")
    def health():
        return {"status": "ok", "version": settings.service_version, "git_sha": os.getenv("APP_GIT_SHA", "unknown"),
                "environment": os.getenv("RELEASE_ENV", "local"), "slot": os.getenv("RELEASE_SLOT", "")}

    @app.get("/ready")
    def ready():
        if not store.ready:
            raise HTTPException(status_code=503, detail={"loaded": list(store.info())})
        return {"status": "ready", "models": {k: v["source"] for k, v in store.info().items()},
                "prediction_store": predictions.counts()}

    gauge_cache = {"at": None}                # None: never refreshed (the clock can start near zero)

    def refresh_store_gauges() -> None:
        """Store-derived gauges (rolling MAE, labelled counts, shadow MAE, drift). SQL aggregates only, and at most
        once per metrics_refresh_seconds, so Prometheus scrapes stay cheap (they used to cost ~1.5 s CPU each)."""
        if gauge_cache["at"] is not None and time.monotonic() - gauge_cache["at"] < settings.metrics_refresh_seconds:
            return
        gauge_cache["at"] = time.monotonic()
        for key in settings.model_names:
            mae = predictions.rolling_mae(key, settings.rolling_mae_window)
            if mae is not None:
                M.ROLLING_MAE.labels(model=key).set(mae)
            M.LABELLED.labels(model=key).set(predictions.labelled_count(key))
        _update_drift_gauges(settings.drift_status_file)
        for key, i in store.shadow_info().items():
            live = predictions.shadow_comparison(key, i["model_id"])
            if "champion_mae" in live:
                M.SHADOW_MAE.labels(model=key, variant="champion").set(live["champion_mae"])
                M.SHADOW_MAE.labels(model=key, variant="challenger").set(live["challenger_mae"])

    @app.get("/metrics")
    def prometheus_metrics():
        refresh_store_gauges()
        return Response(generate_latest(M.REGISTRY), media_type=CONTENT_TYPE_LATEST)

    return app


def _update_drift_gauges(path: str) -> None:
    """Drift gauges come from the latest serving-monitor run (mlops_clearml.serving_monitor)."""
    try:
        with open(path) as f:
            status = json.load(f)
    except (OSError, ValueError):
        return
    for key, s in status.get("models", {}).items():
        if s.get("drift_share") is not None:
            M.DRIFT_SHARE.labels(model=key).set(s["drift_share"])
            M.DRIFTED_COLUMNS.labels(model=key).set(s.get("drifted_columns") or 0)


app = create_app() if os.getenv("INFERENCE_CREATE_APP", "1") == "1" else None
