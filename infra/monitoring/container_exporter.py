"""
Prometheus exporter for container health, CPU, memory and restarts (standard library only).

Reads the Docker API through the mounted socket and only ever sends GET requests. Runs inside the monitoring network;
its port is not published. Numbers are collected in the background so a scrape answers at once.
"""

import http.client
import json
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

SOCKET = os.getenv("DOCKER_SOCKET", "/var/run/docker.sock")
INTERVAL = float(os.getenv("COLLECT_SECONDS", "10"))
HELP = {
    "rvce_container_up": "1 if the container is running",
    "rvce_container_healthy": "1 if the health check passes (only containers that define one)",
    "rvce_container_restarts": "Times Docker restarted the container",
    "rvce_container_cpu_percent": "CPU used, 100 = one full processor",
    "rvce_container_memory_bytes": "Memory in use, without file cache",
    "rvce_container_memory_limit_bytes": "Memory the container may use",
    "rvce_container_exporter_ok": "1 if the last collection reached Docker",
}
_page = b"rvce_container_exporter_ok 0\n"


class _Unix(http.client.HTTPConnection):
    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(SOCKET)


def docker_get(path: str):
    connection = _Unix("localhost", timeout=15)
    try:
        connection.request("GET", path)
        response = connection.getresponse()
        if response.status != 200:
            raise OSError(f"Docker answered {response.status} for {path}")
        return json.loads(response.read())
    finally:
        connection.close()


def cpu_percent(stats: dict) -> float:
    now, before = stats.get("cpu_stats", {}), stats.get("precpu_stats", {})
    used = now.get("cpu_usage", {}).get("total_usage", 0) - before.get("cpu_usage", {}).get("total_usage", 0)
    total = now.get("system_cpu_usage", 0) - before.get("system_cpu_usage", 0)
    return 100.0 * used / total * now.get("online_cpus", 1) if total > 0 and used >= 0 else 0.0


def memory_bytes(stats: dict) -> float:
    memory = stats.get("memory_stats", {})
    return max(memory.get("usage", 0) - memory.get("stats", {}).get("inactive_file", 0), 0)


def inspect(listed: dict, get=docker_get) -> dict:
    """All numbers for one container."""
    details = get(f"/containers/{listed['Id']}/json")
    state = details.get("State", {})
    values = {"rvce_container_up": 1 if state.get("Running") else 0,
              "rvce_container_restarts": details.get("RestartCount", 0)}
    health = state.get("Health", {}).get("Status")
    if health:
        values["rvce_container_healthy"] = 1 if health == "healthy" and state.get("Running") else 0
    if state.get("Running"):
        stats = get(f"/containers/{listed['Id']}/stats?stream=false")
        values.update({"rvce_container_cpu_percent": round(cpu_percent(stats), 3),
                       "rvce_container_memory_bytes": memory_bytes(stats),
                       "rvce_container_memory_limit_bytes": stats.get("memory_stats", {}).get("limit", 0)})
    return {"name": listed["Names"][0].lstrip("/"), "values": values}


def render(containers: list) -> str:
    lines = []
    for metric, text in HELP.items():
        samples = [(c["name"], c["values"][metric]) for c in containers if metric in c["values"]]
        if samples:
            lines += [f"# HELP {metric} {text}", f"# TYPE {metric} gauge"]
            lines += [f'{metric}{{name="{name}"}} {float(value)}' for name, value in sorted(samples)]
    return "\n".join(lines + ["rvce_container_exporter_ok 1"]) + "\n"


def collect(get=docker_get) -> str:
    listed = get("/containers/json?all=true")
    with ThreadPoolExecutor(max_workers=8) as pool:
        return render(list(pool.map(lambda c: inspect(c, get), listed)))


def keep_collecting() -> None:
    global _page
    while True:
        try:
            _page = collect().encode()
        except Exception as exc:                       # keep serving; the gauge says collection failed
            print(f"collection failed: {exc}", flush=True)
            _page = b"rvce_container_exporter_ok 0\n"
        time.sleep(INTERVAL)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/metrics" else 404)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.end_headers()
        if self.path == "/metrics":
            self.wfile.write(_page)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    threading.Thread(target=keep_collecting, daemon=True).start()
    ThreadingHTTPServer(("0.0.0.0", 9101), Handler).serve_forever()    # nosec B104 - container network only
