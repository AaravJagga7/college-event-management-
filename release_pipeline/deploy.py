"""
Container deployment: staging, blue/green production with a weighted nginx router, smoke tests,
Prometheus-based canary analysis, promotion and rollback.

State per environment is kept in reports/releases/state_<env>.json:
  {"live": "blue"|"green"|null, "image": ref, "previous": {"slot":..., "image":...}}
"""

import json
import os
import random
import tempfile
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

import requests

from release_pipeline import vault
from release_pipeline.common import RELEASES, ROOT, GateFailed, load_config, run

NGINX_IMAGE = "nginx:1.30.8-alpine"
NETWORKS = ["rvce-monitoring_monitoring", "clearml_frontend"]
OTHER = {"blue": "green", "green": "blue"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def container_name(env: str, slot: str) -> str:
    return f"rvce-{env}-{slot}"


def state_path(env: str) -> str:
    return os.path.join(RELEASES, f"state_{env}.json")


def read_state(env: str) -> Dict[str, Any]:
    try:
        with open(state_path(env)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"live": None, "image": None, "previous": None}


def write_state(env: str, state: Dict[str, Any]) -> None:
    os.makedirs(RELEASES, exist_ok=True)
    with open(state_path(env), "w") as f:
        json.dump({**state, "updated_at": now()}, f, indent=2)


# ------------------------------------------------------------------------------ containers
def start_slot(env: str, slot: str, image: str, secrets: Optional[Dict[str, str]] = None) -> str:
    """(Re)create one colour of an environment with secrets from Vault passed as environment variables."""
    cfg = load_config()
    port = cfg["environments"][env]["ports"][slot]
    secrets = secrets or vault.environment_secrets(env)
    name = container_name(env, slot)
    run(["docker", "rm", "-f", name], check=False)
    values = {
        "INFERENCE_API_KEYS": json.dumps([secrets["INFERENCE_API_KEY"]]),
        "CLEARML_API_ACCESS_KEY": secrets["CLEARML_API_ACCESS_KEY"], "CLEARML_API_SECRET_KEY": secrets["CLEARML_API_SECRET_KEY"],
        "CLEARML_API_HOST": "http://apiserver:8008", "CLEARML_WEB_HOST": "http://webserver:80",
        "CLEARML_FILES_HOST": "http://fileserver:8081", "CLEARML_CONFIG_FILE": "/app/clearml.conf",
        "INFERENCE_FACULTY_DATA_DIR": "/app/data/faculty", "RELEASE_ENV": env, "RELEASE_SLOT": slot,
    }
    fd, env_file = tempfile.mkstemp(prefix="rvce-env-")   # 0600, removed right after the container starts
    try:
        with os.fdopen(fd, "w") as f:
            f.writelines(f"{k}={v}\n" for k, v in values.items())
        run(["docker", "create", "--name", name, "--init", "--restart", "unless-stopped", "--env-file", env_file,
             "--label", f"rvce.env={env}", "--label", f"rvce.slot={slot}", "--label", "logging=promtail",
             "--network", NETWORKS[0], "-p", f"127.0.0.1:{port}:8000",
             "-v", f"{ROOT}/infra/monitoring/clearml-container.conf:/app/clearml.conf:ro",
             "-v", f"{ROOT}/data/faculty:/app/data/faculty:ro",
             "-v", f"rvce-{env}-models:/app/model_cache", "-v", f"rvce-{env}-store:/app/reports/serving", image])
    finally:
        os.remove(env_file)
    run(["docker", "network", "connect", NETWORKS[1], name])
    run(["docker", "start", name])
    return f"http://127.0.0.1:{port}"


def stop_slot(env: str, slot: str) -> None:
    run(["docker", "rm", "-f", container_name(env, slot)], check=False)


def wait_ready(url: str, timeout_s: float, http: Any = requests, sleep: Callable = time.sleep) -> Dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    last = "no response"
    while time.monotonic() < deadline:
        try:
            r = http.get(f"{url}/ready", timeout=5)
            if r.status_code == 200:
                return r.json()
            last = f"HTTP {r.status_code}: {r.text[:200]}"
        except requests.RequestException as exc:
            last = str(exc)[:200]
        sleep(2)
    raise GateFailed(f"{url} not ready after {timeout_s}s ({last})")


# ------------------------------------------------------------------------------ smoke tests
def sample_booking(rng: Optional[random.Random] = None) -> Dict[str, Any]:
    rng = rng or random.Random()  # nosec B311 - synthetic test traffic
    day = date(2026, 1, 5) + timedelta(days=rng.randrange(300))
    return {"event_date": day.isoformat(), "submitted_date": (day - timedelta(days=rng.randrange(3, 20))).isoformat(),
            "start_time": rng.choice(["9:00am", "11:00am", "2:00pm"]), "duration_min": rng.choice([60, 90, 120]),
            "room_no": rng.choice([100, 101, 102, 103]), "room_capacity": rng.choice([160, 350, 1500]),
            "category": rng.choice(["academic", "cultural", "technical", "sports", "fun_club"]), "event_type": "Important",
            "faculty_designation": "Associate Professor", "faculty_event_count": rng.randrange(40, 90),
            "room_usage_count": rng.randrange(60, 200), "earlier_clash_count": rng.choice([0, 0, 0, 1])}


def smoke_test(url: str, api_key: str, http: Any = requests) -> Dict[str, Any]:
    """End-to-end checks against a running instance. Raises GateFailed listing every failed check."""
    h = {"X-API-Key": api_key}
    booking = sample_booking(random.Random(7))  # nosec B311
    event = {"title": "IEEE International Conference on VLSI Design and Embedded Systems", "format": "international_conference",
             "sponsor": "IEEE", "event_date": "2026-03-12", "start_time": "9:00am", "duration_min": 480,
             "expected_attendance": 300, "assign": False}
    checks: Dict[str, bool] = {}

    def check(name: str, fn: Callable[[], bool]) -> None:
        try:
            checks[name] = bool(fn())
        except Exception:
            checks[name] = False

    check("health", lambda: http.get(f"{url}/health", timeout=5).json()["status"] == "ok")
    check("ready_all_models", lambda: http.get(f"{url}/ready", timeout=10).status_code == 200)
    check("rejects_missing_api_key", lambda: http.post(f"{url}/predict/attendance", json=booking, timeout=10).status_code == 401)
    check("predict_attendance", lambda: http.post(f"{url}/predict/attendance", json=booking, headers=h, timeout=15).json()["predicted_registrations"] >= 0)
    check("predict_budget", lambda: http.post(f"{url}/predict/budget", json=booking, headers=h, timeout=15).json()["predicted_budget_inr"] > 0)
    check("predict_room", lambda: 0 <= http.post(f"{url}/predict/room", json=booking, headers=h, timeout=15).json()["approval_probability"] <= 1)
    check("assign_event", lambda: len(http.post(f"{url}/assign/event", json=event, headers=h, timeout=20).json()["team"]) > 0)
    check("validation_error_is_422", lambda: http.post(f"{url}/predict/attendance", json={}, headers=h, timeout=10).status_code == 422)
    check("metrics", lambda: "inference_requests_total" in http.get(f"{url}/metrics", timeout=10).text)
    failed = [k for k, ok in checks.items() if not ok]
    if failed:
        raise GateFailed(f"smoke test failed at {url}: {failed}")
    return {"url": url, "passed": len(checks), "checks": checks}


# ------------------------------------------------------------------------------ router
def nginx_config(env: str, weights: Dict[str, int]) -> str:
    live = {s: w for s, w in weights.items() if w > 0}
    if not live:
        raise ValueError("router needs at least one slot with weight > 0")
    servers = "".join(f"    server {container_name(env, s)}:8000 weight={w};\n" for s, w in sorted(live.items()))
    return (f"upstream rvce_app {{\n{servers}}}\n"
            "server {\n    listen 80;\n    location / {\n        proxy_pass http://rvce_app;\n"
            "        proxy_set_header Host $host;\n        proxy_set_header X-Request-ID $http_x_request_id;\n"
            "        add_header X-Upstream $upstream_addr always;\n        proxy_next_upstream off;\n    }\n}\n")


def set_traffic(env: str, weights: Dict[str, int]) -> str:
    """Point the environment's router at the given colour weights (atomic nginx reload; creates the router if needed)."""
    port = load_config()["environments"][env]["router_port"]
    conf_dir = os.path.join(ROOT, "infra", "release", "nginx", env)
    os.makedirs(conf_dir, exist_ok=True)
    with open(os.path.join(conf_dir, "default.conf"), "w") as f:
        f.write(nginx_config(env, weights))
    name = f"rvce-{env}-router"
    state = run(["docker", "ps", "--filter", f"name=^{name}$", "--format", "{{.Names}}"]).stdout.strip()
    if state != name:
        run(["docker", "rm", "-f", name], check=False)
        run(["docker", "run", "-d", "--name", name, "--restart", "unless-stopped", "--network", NETWORKS[0],
             "-p", f"127.0.0.1:{port}:80", "-v", f"{conf_dir}:/etc/nginx/conf.d:ro", NGINX_IMAGE])
    else:
        run(["docker", "exec", name, "nginx", "-t"])
        run(["docker", "exec", name, "nginx", "-s", "reload"])
    url = f"http://127.0.0.1:{port}"
    router_wait(url)
    return url


def router_wait(url: str, timeout_s: float = 30.0, http: Any = requests, sleep: Callable = time.sleep) -> None:
    """Block until the router answers, so traffic is not judged while nginx is still starting."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            if http.get(f"{url}/health", timeout=3).status_code == 200:
                return
        except requests.RequestException:
            pass
        if time.monotonic() >= deadline:
            raise GateFailed(f"router at {url} did not answer within {timeout_s:.0f}s")
        sleep(1)


# ------------------------------------------------------------------------------ canary analysis (Prometheus)
def prom_query(base: str, query: str, http: Any = requests) -> Optional[float]:
    r = http.get(f"{base}/api/v1/query", params={"query": query}, timeout=10)
    r.raise_for_status()
    result = r.json()["data"]["result"]
    if not result:
        return None
    value = float(result[0]["value"][1])
    return None if value != value else value  # NaN -> None


def canary_metrics(env: str, slot: str, window_s: int, http: Any = requests) -> Dict[str, Optional[float]]:
    base = load_config()["canary"]["prometheus"]
    sel = f'env="{env}",slot="{slot}",endpoint=~"/predict/.*"'
    window = f"{max(window_s, 30)}s"
    return {
        "requests": prom_query(base, f"sum(increase(inference_requests_total{{{sel}}}[{window}]))", http),
        "errors": prom_query(base, f'sum(increase(inference_requests_total{{{sel},status=~"5.."}}[{window}])) or vector(0)', http),
        "p95_ms": prom_query(base, f"1000 * histogram_quantile(0.95, sum by (le) (rate(inference_request_latency_seconds_bucket{{{sel}}}[{window}])))", http),
    }


def judge(metrics: Dict[str, Optional[float]], cfg: Dict[str, Any]) -> List[str]:
    """Reasons to roll back (empty = healthy). Missing data is a failure, never a pass."""
    requests_seen = metrics.get("requests") or 0.0
    if requests_seen < cfg["min_requests"]:
        return [f"only {requests_seen:.0f} requests observed on the new colour (need {cfg['min_requests']})"]
    reasons = []
    error_rate = (metrics.get("errors") or 0.0) / requests_seen
    if error_rate > cfg["max_error_rate"]:
        reasons.append(f"5xx error rate {error_rate:.1%} > {cfg['max_error_rate']:.1%}")
    if metrics.get("p95_ms") is None:
        reasons.append("no latency data for the new colour")
    elif metrics["p95_ms"] > cfg["max_p95_ms"]:
        reasons.append(f"p95 latency {metrics['p95_ms']:.1f} ms > {cfg['max_p95_ms']} ms")
    return reasons


def send_traffic(url: str, api_key: str, n: int, duration_s: float, http: Any = requests, sleep: Callable = time.sleep) -> Dict[str, int]:
    """Synthetic prediction requests through the router, spread over several Prometheus scrapes."""
    session = http.Session() if hasattr(http, "Session") else http
    codes: Dict[str, int] = {}
    rng = random.Random()  # nosec B311
    for i in range(n):
        endpoint = ("attendance", "budget", "room")[i % 3]
        try:
            code = str(session.post(f"{url}/predict/{endpoint}", json=sample_booking(rng), headers={"X-API-Key": api_key}, timeout=15).status_code)
        except requests.RequestException:
            code = "unreachable"
        codes[code] = codes.get(code, 0) + 1
        sleep(duration_s / max(n, 1))
    return codes


def analyse_step(env: str, slot: str, url: str, api_key: str, cfg: Dict[str, Any], traffic: Callable = send_traffic,
                 metrics_fn: Callable = canary_metrics, sleep: Callable = time.sleep, step_traffic_s: float = 35.0) -> Dict[str, Any]:
    started = time.monotonic()
    codes = traffic(url, api_key, cfg["requests_per_step"], step_traffic_s)
    if codes.get("unreachable") or any(c.startswith("5") for c in codes):
        client_errors = sum(v for c, v in codes.items() if c == "unreachable" or c.startswith("5"))
        if client_errors / sum(codes.values()) > cfg["max_error_rate"]:
            return {"healthy": False, "reasons": [f"client saw {client_errors} failed requests: {codes}"], "codes": codes}
    deadline = time.monotonic() + cfg["settle_timeout_s"]
    while True:
        m = metrics_fn(env, slot, int(time.monotonic() - started) + 15)
        reasons = judge(m, cfg)
        waiting = reasons and ("observed" in reasons[0] or "no latency" in reasons[0])
        if not waiting or time.monotonic() > deadline:
            return {"healthy": not reasons, "reasons": reasons, "metrics": m, "codes": codes}
        sleep(5)


# ------------------------------------------------------------------------------ blue/green rollout
def rollback(env: str, reason: str) -> Dict[str, Any]:
    """Send all traffic back to the previous live colour and remove the failed one."""
    state = read_state(env)
    candidate = state.get("candidate")
    live = state.get("live")
    if candidate:                                   # rollout in progress: keep the live colour
        if live:
            set_traffic(env, {live: 100})
        else:
            run(["docker", "rm", "-f", f"rvce-{env}-router"], check=False)
        stop_slot(env, candidate["slot"])
        write_state(env, {**state, "candidate": None, "last_rollback": {"at": now(), "reason": reason}})
        return {"rolled_back": candidate["slot"], "serving": live, "reason": reason}
    previous = state.get("previous")
    if not previous:
        raise GateFailed(f"nothing to roll back to in {env}")
    url = f"http://127.0.0.1:{load_config()['environments'][env]['ports'][previous['slot']]}"
    running = run(["docker", "ps", "--filter", f"name=^{container_name(env, previous['slot'])}$", "-q"]).stdout.strip()
    if not running:
        start_slot(env, previous["slot"], previous["image"])
    wait_ready(url, load_config()["smoke"]["ready_timeout_s"])
    set_traffic(env, {previous["slot"]: 100})
    write_state(env, {"live": previous["slot"], "image": previous["image"], "candidate": None,
                      "previous": {"slot": live, "image": state.get("image")}, "last_rollback": {"at": now(), "reason": reason}})
    return {"rolled_back": live, "serving": previous["slot"], "reason": reason}


def blue_green_canary(env: str, image: str, log: Callable[[str], None] = print, secrets_fn: Callable = None,
                      analyse: Callable = analyse_step) -> Dict[str, Any]:
    """
    Start the idle colour with `image`, smoke it, shift traffic in steps while judging Prometheus metrics,
    then make it live. Any failure rolls traffic back and raises GateFailed.
    """
    cfg = load_config()
    secrets = (secrets_fn or vault.environment_secrets)(env)
    state = read_state(env)
    live = state.get("live")
    new = OTHER[live] if live else "blue"
    write_state(env, {**state, "candidate": {"slot": new, "image": image}})
    history = []
    try:
        url = start_slot(env, new, image, secrets)
        wait_ready(url, cfg["smoke"]["ready_timeout_s"])
        smoke_test(url, secrets["INFERENCE_API_KEY"])
        log(f"{env}: {new} is up with {image} and passed smoke tests")
        for weight in (cfg["canary"]["steps"] if live else [100]):
            router = set_traffic(env, {new: weight, **({live: 100 - weight} if live else {})})
            log(f"{env}: {weight}% traffic -> {new}")
            verdict = analyse(env, new, router, secrets["INFERENCE_API_KEY"], cfg["canary"])
            history.append({"weight": weight, **verdict})
            log(f"{env}: canary {weight}%: {'healthy' if verdict['healthy'] else 'UNHEALTHY ' + str(verdict['reasons'])} {verdict.get('metrics', '')}")
            if not verdict["healthy"]:
                raise GateFailed(f"canary at {weight}% failed: {verdict['reasons']}")
    except Exception as exc:
        result = rollback(env, str(exc)[:500])
        log(f"{env}: rolled back: {result}")
        raise GateFailed(f"rollout of {image} failed and was rolled back ({exc})") from exc
    # keep the old colour running so rollback is instant
    write_state(env, {"live": new, "image": image, "candidate": None,
                      "previous": {"slot": live, "image": state.get("image")} if live else None})
    return {"live": new, "image": image, "previous": live, "canary": history}
