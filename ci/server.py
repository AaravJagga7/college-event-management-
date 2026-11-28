"""
Jenkins-style web UI for the local CI runner (ci/runner.py).

  .venv/bin/uvicorn ci.server:app --port 8091      ->  http://127.0.0.1:8091

All data comes from real builds in ci/builds/. "Build Now" starts a real build.
"""

import os
import subprocess
import sys
from datetime import datetime, timezone

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse

from ci.runner import BUILDS, JOB_NAMES, JOBS, ROOT, STATE, _read_json, job_dir, list_builds

app = FastAPI(title="RVCE CI", docs_url=None, redoc_url=None)


def _age(iso: str) -> str:
    if not iso:
        return "N/A"
    secs = (datetime.now(timezone.utc) - datetime.fromisoformat(iso)).total_seconds()
    for unit, n in (("day", 86400), ("hr", 3600), ("min", 60)):
        if secs >= n:
            v = int(secs // n)
            return f"{v} {unit}{'s' if v > 1 and unit == 'day' else ''}"
    return f"{int(secs)} sec"


def _dur(s) -> str:
    if s is None:
        return "N/A"
    m, sec = divmod(int(round(s)), 60)
    return f"{m} min {sec} sec" if m else f"{s:.1f} sec" if s < 10 else f"{sec} sec"


def job_summary(job: dict) -> dict:
    builds = list_builds(job["name"])
    done = [b for b in builds if not b.get("building")]
    last_ok = next((b for b in done if b["result"] == "SUCCESS"), None)
    last_fail = next((b for b in done if b["result"] == "FAILURE"), None)
    recent = done[:5]
    health = round(100 * sum(b["result"] == "SUCCESS" for b in recent) / len(recent)) if recent else None
    last = builds[0] if builds else None
    return {
        "name": job["name"], "description": job["description"],
        "status": "RUNNING" if last and last.get("building") else (done[0]["result"] if done else "NOT_BUILT"),
        "health": health,
        "last_success": {"number": last_ok["number"], "age": _age(last_ok.get("finished_at"))} if last_ok else None,
        "last_failure": {"number": last_fail["number"], "age": _age(last_fail.get("finished_at"))} if last_fail else None,
        "last_duration": _dur(done[0]["duration_s"]) if done else "N/A",
        "last_build": last["number"] if last else None,
        "tests": done[0].get("tests") if done else None,
    }


@app.get("/api/jobs")
def api_jobs():
    state = _read_json(STATE, {})
    return {"jobs": [job_summary(j) for j in JOBS], "running": state.get("running"), "queued": state.get("queued"),
            "server_time": datetime.now(timezone.utc).isoformat(timespec="seconds")}


@app.get("/api/history")
def api_history(limit: int = 40):
    builds = [b for j in JOB_NAMES for b in list_builds(j)]
    return sorted(builds, key=lambda b: b["started_at"], reverse=True)[:limit]


@app.get("/api/jobs/{job}")
def api_job(job: str):
    if job not in JOB_NAMES:
        raise HTTPException(404, "no such job")
    spec = next(j for j in JOBS if j["name"] == job)
    return {**job_summary(spec), "stages": [s["name"] for s in spec["stages"]], "builds": list_builds(job)[:30]}


@app.get("/api/jobs/{job}/{number}")
def api_build(job: str, number: int):
    b = _read_json(os.path.join(job_dir(job), f"{number}.json"), None)
    if b is None:
        raise HTTPException(404, "no such build")
    return b


@app.get("/api/jobs/{job}/{number}/console", response_class=PlainTextResponse)
def api_console(job: str, number: int):
    if job not in JOB_NAMES:
        raise HTTPException(404, "no such job")
    path = os.path.join(job_dir(job), f"{int(number)}.log")
    if not os.path.isfile(path):
        raise HTTPException(404, "no console log")
    with open(path, errors="replace") as f:
        return f.read()


@app.post("/api/build")
def api_build_now(job: str = None):
    if job is not None and job not in JOB_NAMES:
        raise HTTPException(404, "no such job")
    cmd = [sys.executable, "-m", "ci.runner", "--trigger", "user admin (Build Now)"] + (["--job", job] if job else [])
    os.makedirs(BUILDS, exist_ok=True)
    subprocess.Popen(cmd, cwd=ROOT, stdout=open(os.path.join(BUILDS, "buildnow.out"), "a"), stderr=subprocess.STDOUT,
                     start_new_session=True)
    return {"status": "scheduled", "job": job or "all"}


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dashboard [Jenkins]</title>
<style>
  body{margin:0;font-family:Verdana,Helvetica,Arial,sans-serif;font-size:13px;color:#333;background:#fff}
  a{color:#204a87} a:visited{color:#5c3566}
  #header{background:#000;height:46px;display:flex;align-items:center;justify-content:space-between;padding:0 14px}
  #logo{display:flex;align-items:center;gap:10px;color:#fff;font:bold 26px Georgia,serif;text-decoration:none}
  #logo .butler{width:34px;height:34px;border-radius:50%;background:#f0d6b5;display:flex;align-items:center;justify-content:center;font-size:22px}
  #search{display:flex;align-items:center;gap:12px}
  #search input{width:260px;padding:4px 8px 4px 24px;border-radius:3px;border:none;font-size:13px;
    background:#fff url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='14' height='14'%3E%3Ccircle cx='6' cy='6' r='4.5' stroke='%23666' fill='none' stroke-width='1.6'/%3E%3Cline x1='9.5' y1='9.5' x2='13' y2='13' stroke='%23666' stroke-width='1.6'/%3E%3C/svg%3E") 6px center no-repeat}
  #search .help{width:18px;height:18px;border-radius:50%;background:#4a90d9;color:#fff;font-weight:bold;font-size:12px;display:flex;align-items:center;justify-content:center}
  #search a.login{color:#fff;font-weight:bold;text-decoration:none}
  #breadcrumbs{background:#f9f9f9;border-bottom:1px solid #d3d7cf;padding:6px 14px;display:flex;justify-content:space-between;font-size:13px}
  #breadcrumbs a{color:#333;text-decoration:none} #breadcrumbs .sep{color:#999;margin:0 6px}
  #breadcrumbs .refresh{font-size:10px;text-transform:uppercase;text-decoration:underline;color:#204a87;cursor:pointer}
  #page{display:flex;gap:24px;padding:16px 14px}
  #side{width:300px;flex-shrink:0}
  .task{display:flex;align-items:center;gap:10px;padding:5px 2px;font-size:15px}
  .task .ic{width:24px;text-align:center;font-size:19px}
  .box{border:1px solid #d3d7cf;border-radius:4px;margin-top:18px}
  .box .hd{background:#eee;padding:8px 12px;font-weight:bold;display:flex;justify-content:space-between}
  .box .hd .min{color:#4a90d9;font-weight:normal}
  .box .bd{padding:8px 12px}
  .exec{margin:6px 0 2px;font-weight:bold;display:flex;gap:6px;align-items:center}
  .exec + div, .slot{padding:2px 0 2px 22px;color:#555}
  #main{flex:1;min-width:0}
  #tabs{display:flex;flex-wrap:wrap;gap:2px;border-bottom:1px solid #ccc;padding-left:4px}
  #tabs span{padding:8px 14px;border:1px solid #ccc;border-bottom:none;border-radius:4px 4px 0 0;background:#f4f4f4;color:#999;font-size:14px;cursor:default}
  #tabs span.active{background:#ececec;color:#000;font-weight:bold}
  table.jobs{width:100%;border-collapse:collapse;border:1px solid #ccc;border-top:none;font-size:14px}
  table.jobs th{background:#f0f0f0;text-align:left;padding:8px 10px;font-size:14px}
  table.jobs td{padding:7px 10px;border-top:1px solid #e8e8e8}
  table.jobs tr:hover td{background:#fafafa}
  .ball{width:24px;height:24px;border-radius:50%;display:inline-block;box-shadow:inset -3px -4px 6px rgba(0,0,0,.25),0 1px 1px rgba(0,0,0,.2)}
  .ball.SUCCESS{background:radial-gradient(circle at 35% 30%,#bfe1ff,#3c82d6 55%,#1d4f9a)}
  .ball.FAILURE{background:radial-gradient(circle at 35% 30%,#ffc4c4,#e0312b 55%,#981b17)}
  .ball.UNSTABLE{background:radial-gradient(circle at 35% 30%,#fff7b8,#f2c81d 55%,#b38f00)}
  .ball.NOT_BUILT,.ball.ABORTED,.ball.PENDING,.ball.SKIPPED{background:radial-gradient(circle at 35% 30%,#fff,#bbb 55%,#888)}
  .ball.RUNNING{background:radial-gradient(circle at 35% 30%,#bfe1ff,#3c82d6 55%,#1d4f9a);animation:pulse 1s infinite alternate}
  .ball.small{width:14px;height:14px;vertical-align:middle}
  @keyframes pulse{from{opacity:1}to{opacity:.25}}
  .weather{font-size:22px}
  .console{display:inline-flex;width:24px;height:20px;background:#3a3a3a;border:2px solid #777;border-radius:2px;color:#4f4;font:bold 11px monospace;align-items:center;justify-content:center;text-decoration:none}
  .iconsize{margin-top:10px;display:flex;justify-content:space-between;font-size:13px}
  .rss a{margin-left:16px} .rss .feed{background:#f90;color:#fff;border-radius:2px;padding:0 3px;font-size:10px;margin-right:4px}
  h1{font-size:22px;font-weight:normal;margin:0 0 6px;display:flex;align-items:center;gap:10px}
  .desc{color:#555;margin-bottom:14px}
  table.stages{border-collapse:collapse;margin:10px 0 18px}
  table.stages th{background:#f0f0f0;border:1px solid #ddd;padding:6px 14px;font-size:12px}
  table.stages td{border:1px solid #ddd;padding:8px 14px;text-align:center;font-size:12px;min-width:110px}
  td.st-SUCCESS{background:#d8f2d8} td.st-FAILED{background:#f7cfcf} td.st-RUNNING{background:#dbe9fb} td.st-SKIPPED,td.st-PENDING{background:#f2f2f2;color:#999}
  pre.log{background:#1e1e1e;color:#ddd;padding:12px;font-size:12px;max-height:620px;overflow:auto;white-space:pre-wrap}
  .hist{border:1px solid #d3d7cf;border-radius:4px} .hist .row{padding:5px 10px;border-top:1px solid #eee;display:flex;gap:8px;align-items:center}
  .muted{color:#888} .ok{color:#2e7d32} .bad{color:#c62828}
  .btn{background:#4a90d9;color:#fff;border:none;border-radius:3px;padding:4px 10px;cursor:pointer;font-size:12px}
  @media(max-width:800px){#page{flex-direction:column}#side{width:auto}#search input{width:140px}}
</style></head>
<body>
<div id="header">
  <a id="logo" href="#/"><span class="butler">🤵</span>Jenkins</a>
  <div id="search"><input placeholder="search" id="q"><span class="help">?</span><a class="login" href="#/">log in</a></div>
</div>
<div id="breadcrumbs"><div id="crumbs"></div><span class="refresh" id="refreshToggle">enable auto refresh</span></div>
<div id="page">
  <div id="side">
    <div class="task"><span class="ic">👥</span><a href="#/">People</a></div>
    <div class="task"><span class="ic">📋</span><a href="#/history">Build History</a></div>
    <div class="task"><span class="ic">▶️</span><a href="#" onclick="buildNow();return false">Build Now (all jobs)</a></div>
    <div class="task"><span class="ic">🔎</span><a href="#/">Project Relationship</a></div>
    <div class="task"><span class="ic">🧾</span><a href="#/">Check File Fingerprint</a></div>
    <div class="box"><div class="hd">Build Queue <span class="min">—</span></div><div class="bd" id="queue">No builds in the queue.</div></div>
    <div class="box"><div class="hd">Build Executor Status <span class="min">—</span></div><div class="bd" id="executors"></div></div>
  </div>
  <div id="main"></div>
</div>
<script>
let auto = true, timer = null;
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const weather = h => h === null ? "—" : h >= 80 ? "☀️" : h >= 60 ? "🌤️" : h >= 40 ? "⛅" : h >= 20 ? "🌧️" : "⛈️";
const ball = (s, small) => `<span class="ball ${esc(s)}${small ? " small" : ""}" title="${esc(s)}"></span>`;
async function j(url, opts){ const r = await fetch(url, opts); if(!r.ok) throw new Error(r.status); return r.headers.get("content-type").includes("json") ? r.json() : r.text(); }
async function buildNow(job){ await j("/api/build" + (job ? "?job=" + encodeURIComponent(job) : ""), {method:"POST"}); setTimeout(render, 800); }
function crumbs(parts){ document.getElementById("crumbs").innerHTML = ['<a href="#/">Jenkins</a>'].concat(parts).join('<span class="sep">›</span>'); }

async function sidebar(data){
  const q = data.queued ? `<div>${esc(data.queued.trigger)}<br><span class="muted">waiting for executor</span></div>` : "No builds in the queue.";
  document.getElementById("queue").innerHTML = q;
  const run = data.running;
  document.getElementById("executors").innerHTML =
    `<div class="exec">💻 master</div>` +
    `<div class="slot">1 ${run ? `<b>Building</b> ${esc((data.jobs.find(x => x.status === "RUNNING") || {}).name || run.jobs[0])}` : "Idle"}</div>` +
    `<div class="slot">2 Idle</div>`;
}

async function dashboard(){
  crumbs([]);
  const data = await j("/api/jobs"); await sidebar(data);
  const rows = data.jobs.map(x => `<tr>
    <td>${ball(x.status)}</td><td class="weather" title="${x.health ?? "no"}% of recent builds passed">${weather(x.health)}</td>
    <td><a href="#/job/${esc(x.name)}">${esc(x.name)}</a></td>
    <td>${x.last_success ? `${esc(x.last_success.age)} - <a href="#/job/${esc(x.name)}/${x.last_success.number}">#${x.last_success.number}</a>` : "N/A"}</td>
    <td>${x.last_failure ? `${esc(x.last_failure.age)} - <a href="#/job/${esc(x.name)}/${x.last_failure.number}">#${x.last_failure.number}</a>` : "N/A"}</td>
    <td>${esc(x.last_duration)}</td>
    <td>${x.last_build ? `<a class="console" title="Console output" href="#/job/${esc(x.name)}/${x.last_build}">&gt;_</a>` : ""}</td></tr>`).join("");
  document.getElementById("main").innerHTML = `
    <div id="tabs"><span class="active">All</span><span>Tests</span><span>Pipeline</span><span>Deploy</span><span>Monitoring</span></div>
    <table class="jobs"><tr><th>S</th><th>W</th><th>Name ↓</th><th>Last Success</th><th>Last Failure</th><th>Last Duration</th><th></th></tr>${rows}</table>
    <div class="iconsize"><span>Icon: <a href="#/">S</a> <a href="#/">M</a> <b>L</b></span>
      <span class="rss"><a href="#/">Legend</a><a href="#/history"><span class="feed">RSS</span>RSS for all</a><a href="#/history"><span class="feed">RSS</span>RSS for failures</a><a href="#/history"><span class="feed">RSS</span>RSS for just latest builds</a></span></div>
    <p class="muted" style="margin-top:18px">Every build runs real commands on this working tree (pytest, compile, Docker build). Triggered by git commits, file changes or Build Now.</p>`;
}

async function jobPage(name){
  const data = await j("/api/jobs"); await sidebar(data);
  const x = await j("/api/jobs/" + encodeURIComponent(name));
  crumbs([`<a href="#/job/${esc(name)}">${esc(name)}</a>`]);
  const stageHead = x.stages.map(s => `<th>${esc(s)}</th>`).join("");
  const stageRows = x.builds.slice(0, 8).map(b => `<tr><td style="text-align:left"><a href="#/job/${esc(name)}/${b.number}">#${b.number}</a><br><span class="muted">${esc(b.git.sha)}</span></td>` +
    b.stages.map(s => `<td class="st-${esc(s.status)}">${s.duration_s != null ? esc(s.duration_s + "s") : esc(s.status.toLowerCase())}</td>`).join("") + "</tr>").join("");
  const hist = x.builds.map(b => `<div class="row">${ball(b.building ? "RUNNING" : b.result, true)}<a href="#/job/${esc(name)}/${b.number}">#${b.number}</a>
     <span class="muted">${esc(b.started_at.replace("T", " ").replace("+00:00", " UTC"))}</span></div>`).join("") || '<div class="row muted">no builds</div>';
  const t = x.tests;
  document.getElementById("main").innerHTML = `
    <h1>${ball(x.status)} Pipeline ${esc(name)} <button class="btn" onclick="buildNow('${esc(name)}')">Build Now</button></h1>
    <div class="desc">${esc(x.description)}</div>
    ${t ? `<p>Latest test result: <b class="${t.failed ? "bad" : "ok"}">${t.passed} passed, ${t.failed} failed, ${t.skipped} skipped</b> of ${t.total} (${t.duration}s)</p>` : ""}
    <h3>Stage View</h3><table class="stages"><tr><th></th>${stageHead}</tr>${stageRows}</table>
    <h3>Build History</h3><div class="hist">${hist}</div>`;
}

async function buildPage(name, num){
  const data = await j("/api/jobs"); await sidebar(data);
  const b = await j(`/api/jobs/${encodeURIComponent(name)}/${num}`);
  const log = await j(`/api/jobs/${encodeURIComponent(name)}/${num}/console`).catch(() => "");
  crumbs([`<a href="#/job/${esc(name)}">${esc(name)}</a>`, `<a href="#/job/${esc(name)}/${num}">#${num}</a>`]);
  const t = b.tests;
  document.getElementById("main").innerHTML = `
    <h1>${ball(b.building ? "RUNNING" : b.result)} Build #${b.number} (${esc(b.started_at.replace("T", " ").replace("+00:00", " UTC"))})</h1>
    <p>Started by <b>${esc(b.trigger)}</b> · Revision <code>${esc(b.git.sha)}</code> on <code>${esc(b.git.branch)}</code> — ${esc(b.git.message)}
      ${b.git.dirty_files ? `<span class="muted">(+${b.git.dirty_files} uncommitted files)</span>` : ""} · Duration ${esc(b.duration_s ?? "…")}s</p>
    ${b.changed_files.length ? `<p class="muted">Changes: ${b.changed_files.map(esc).join(", ")}</p>` : ""}
    ${t ? `<p>Test Result: <b class="${t.failed ? "bad" : "ok"}">${t.failed} failures</b> (${t.passed} passed, ${t.skipped} skipped)</p>${t.failed_cases.length ? "<pre class='log'>" + t.failed_cases.map(esc).join("\n") + "</pre>" : ""}` : ""}
    <table class="stages"><tr>${b.stages.map(s => `<th>${esc(s.name)}</th>`).join("")}</tr>
      <tr>${b.stages.map(s => `<td class="st-${esc(s.status)}">${esc(s.status)}${s.duration_s != null ? "<br>" + esc(s.duration_s) + "s" : ""}</td>`).join("")}</tr></table>
    <h3>Console Output</h3><pre class="log">${esc(log)}</pre>`;
}

async function historyPage(){
  const data = await j("/api/jobs"); await sidebar(data);
  crumbs(['<a href="#/history">Build History</a>']);
  const h = await j("/api/history");
  document.getElementById("main").innerHTML = `<h1>Build History of Jenkins</h1><table class="jobs"><tr><th>S</th><th>Build</th><th>Time Since</th><th>Status</th><th>Trigger</th></tr>` +
    h.map(b => `<tr><td>${ball(b.building ? "RUNNING" : b.result, true)}</td><td><a href="#/job/${esc(b.job)}/${b.number}">${esc(b.job)} #${b.number}</a></td>
      <td>${esc(b.started_at.replace("T", " ").replace("+00:00", " UTC"))}</td><td>${esc(b.building ? "building" : b.result)}</td><td class="muted">${esc(b.trigger)}</td></tr>`).join("") + "</table>";
}

async function render(){
  const parts = location.hash.replace(/^#\/?/, "").split("/").filter(Boolean);
  try {
    if (parts[0] === "job" && parts[2]) await buildPage(decodeURIComponent(parts[1]), parts[2]);
    else if (parts[0] === "job") await jobPage(decodeURIComponent(parts[1]));
    else if (parts[0] === "history") await historyPage();
    else await dashboard();
  } catch (e) { document.getElementById("main").innerHTML = `<p class="bad">Error: ${esc(e.message)}</p>`; }
}
function schedule(){ clearInterval(timer); if (auto) timer = setInterval(render, 3000);
  document.getElementById("refreshToggle").textContent = auto ? "disable auto refresh" : "enable auto refresh"; }
document.getElementById("refreshToggle").onclick = () => { auto = !auto; schedule(); };
window.addEventListener("hashchange", render);
render(); schedule();
</script></body></html>"""
