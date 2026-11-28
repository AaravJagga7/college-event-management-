"""Prometheus metrics for the inference service (scraped from /metrics)."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry()

REQUESTS = Counter("inference_requests_total", "HTTP requests", ["endpoint", "method", "status"], registry=REGISTRY)
LATENCY = Histogram("inference_request_latency_seconds", "Request latency", ["endpoint"], registry=REGISTRY,
                    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
ERRORS = Counter("inference_errors_total", "Failed requests by error type", ["endpoint", "error_type"], registry=REGISTRY)
PREDICTIONS = Counter("inference_predictions_total", "Predictions served", ["model"], registry=REGISTRY)
PREDICTION_VALUE = Histogram("inference_prediction_value", "Distribution of predicted values", ["model"],
                             registry=REGISTRY, buckets=(0.1, 0.25, 0.5, 0.75, 0.9, 1, 50, 100, 250, 500, 1000, 1500,
                                                         2000, 25000, 50000, 100000, 200000, 400000, 800000))
MODEL_INFO = Gauge("inference_model_info", "Active model version (value 1)",
                   ["model", "model_name", "model_id", "source", "lakefs_commit"], registry=REGISTRY)
MODEL_LOADED_AT = Gauge("inference_model_loaded_timestamp_seconds", "When the model was loaded", ["model"], registry=REGISTRY)
DRIFT_SHARE = Gauge("inference_drift_share", "Evidently drift share (latest monitoring run)", ["model"], registry=REGISTRY)
DRIFTED_COLUMNS = Gauge("inference_drifted_columns", "Drifted feature columns (latest monitoring run)", ["model"], registry=REGISTRY)
ROLLING_MAE = Gauge("inference_rolling_mae", "MAE over the most recent labelled predictions", ["model"], registry=REGISTRY)
LABELLED = Gauge("inference_labelled_predictions", "Predictions with ground truth", ["model"], registry=REGISTRY)


def set_model_info(info: dict) -> None:
    MODEL_INFO.clear()
    for key, i in info.items():
        MODEL_INFO.labels(model=key, model_name=i["name"], model_id=i["model_id"], source=i["source"],
                          lakefs_commit=(i.get("lakefs_commit") or "")[:12]).set(1)

SHADOW_PREDICTIONS = Counter("inference_shadow_predictions_total", "Challenger predictions scored in shadow", ["model", "status"],
                             registry=REGISTRY)
SHADOW_INFO = Gauge("inference_shadow_model_info", "Challenger currently shadow-scored (value 1)", ["model", "model_id"],
                    registry=REGISTRY)
SHADOW_MAE = Gauge("inference_shadow_rolling_mae", "MAE on labelled live requests: champion vs shadow challenger",
                   ["model", "variant"], registry=REGISTRY)


def set_shadow_info(info: dict) -> None:
    SHADOW_INFO.clear()
    for key, i in info.items():
        SHADOW_INFO.labels(model=key, model_id=i["model_id"]).set(1)

FACULTY_ALLOCATIONS = Counter("inference_faculty_allocations_total", "Faculty allocation requests", ["department", "outcome"],
                              registry=REGISTRY)
NOTIFICATIONS = Counter("inference_notifications_queued_total", "Coordinator notifications queued", ["channel"], registry=REGISTRY)

EVENT_ROUTING = Counter("inference_event_routing_total", "Events routed to a department", ["department", "source"], registry=REGISTRY)
EVENT_ROLES = Counter("inference_event_roles_assigned_total", "Teacher roles assigned to events", ["role"], registry=REGISTRY)
