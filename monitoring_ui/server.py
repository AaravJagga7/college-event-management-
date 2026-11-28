"""
Evidently Model Drift page (http://127.0.0.1:8097): the Evidently drift + performance reports of the live API,
current drift numbers, a button to re-run Evidently, and the model retraining buttons.

Runs on the host with the project venv (it launches the real Evidently monitor and retraining trigger).
  .venv/bin/uvicorn monitoring_ui.server:app --host 127.0.0.1 --port 8097
"""

import json
import os
import re
import shlex
import subprocess
from datetime import datetime

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(ROOT, ".venv", "bin", "python")
REPORTS = os.path.join(ROOT, "reports", "serving", "evidently")
STATUS = os.path.join(ROOT, "reports", "serving", "drift_status.json")
JOBS = os.path.join(ROOT, "reports", "serving", "jobs")
app = FastAPI(title="Evidently Model Drift", docs_url=None, redoc_url=None)


def _start(kind: str, cmd: list) -> dict:
    os.makedirs(JOBS, exist_ok=True)
    running = [f for f in os.listdir(JOBS) if f.endswith(".running")]
    if running:
        raise HTTPException(409, f"already running: {running[0][:-8]}")
    rid = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + kind
    log, marker = os.path.join(JOBS, f"{rid}.log"), os.path.join(JOBS, f"{rid}.running")
    open(marker, "w").close()
    shell = f'{" ".join(shlex.quote(c) for c in cmd)} > {shlex.quote(log)} 2>&1; rm -f {shlex.quote(marker)}'
    subprocess.Popen(["/bin/sh", "-c", shell], cwd=ROOT, start_new_session=True, env={**os.environ, "RVCE_PROJECT_ROOT": ROOT})
    return {"status": "started", "id": rid}


@app.post("/api/evidently/run")
def run_evidently():
    """Re-run Evidently (drift + performance) on the live API's logged requests vs the lakeFS reference."""
    return _start("evidently", [PY, "-m", "mlops_clearml.serving_monitor"])


@app.post("/api/retrain")
def retrain(mode: str = "check", reason: str = ""):
    """check: retrain only if drift / rolling MAE / new-data rules fire (min samples + cooldown); dry-run: decide only;
    force: retrain now (needs a reason). Each decision is a ClearML task; promotion still needs the `approved` tag."""
    if mode not in ("check", "dry-run", "force"):
        raise HTTPException(400, "mode must be check, dry-run or force")
    if mode == "force" and len(reason.strip()) < 5:
        raise HTTPException(400, "a forced retrain needs a reason (at least 5 characters)")
    cmd = [PY, "-m", "mlops_clearml.retrain_trigger"]
    if mode == "dry-run":
        cmd.append("--dry-run")
    if mode == "force":
        cmd += ["--force", "--reason", re.sub(r"[^\w .,:;()/-]", "", reason)[:200]]
    return _start(f"retrain_{mode}", cmd)


def _decision(text: str):
    start = text.rfind("\n{\n")
    try:
        return json.loads(text[start + 1:]) if start >= 0 else None
    except ValueError:
        return None


@app.get("/api/jobs")
def jobs(limit: int = 25):
    if not os.path.isdir(JOBS):
        return {"jobs": []}
    out = []
    for f in sorted((f for f in os.listdir(JOBS) if f.endswith(".log")), reverse=True)[:limit]:
        rid = f[:-4]
        d = _decision(open(os.path.join(JOBS, f), errors="replace").read()) or {}
        out.append({"id": rid, "kind": rid.split("-", 2)[2], "running": os.path.exists(os.path.join(JOBS, rid + ".running")),
                    "decision": d.get("decision"), "reasons": d.get("reasons", []), "ignored": d.get("ignored", []),
                    "cooldown_until": d.get("cooldown_until"), "lakefs_branch": d.get("lakefs_branch"),
                    "clearml_task_id": d.get("clearml_task_id")})
    return {"jobs": out}


@app.get("/api/jobs/{rid}/log", response_class=PlainTextResponse)
def job_log(rid: str):
    if not re.fullmatch(r"[\w-]+", rid) or not os.path.isfile(os.path.join(JOBS, f"{rid}.log")):
        raise HTTPException(404, "no such job")
    return open(os.path.join(JOBS, f"{rid}.log"), errors="replace").read()[-60000:]


@app.get("/api/status")
def status():
    if not os.path.isfile(STATUS):
        return {"models": {}}
    return json.load(open(STATUS))


@app.get("/reports")
def reports():
    return sorted(f for f in os.listdir(REPORTS) if f.endswith(".html")) if os.path.isdir(REPORTS) else []


@app.get("/reports/{name}")
def report(name: str):
    path = os.path.join(REPORTS, os.path.basename(name))
    if not name.endswith(".html") or not os.path.isfile(path):
        raise HTTPException(404, "no such report")
    return FileResponse(path, media_type="text/html")


@app.get("/", response_class=HTMLResponse)
def index():
    return PAGE


PAGE = r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evidently Model Drift</title>
<style>
 :root{--ink:#1d2433;--muted:#64748b;--line:#e2e8f0;--brand:#ed0400;--ok:#16a34a;--warn:#d97706;--bad:#dc2626;--bg:#f6f7fb}
 *{box-sizing:border-box}body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;color:var(--ink);background:var(--bg)}
 header{background:#fff;border-bottom:1px solid var(--line);padding:12px 22px;display:flex;align-items:center;gap:14px}
 .logo{font-weight:800;font-size:20px}.logo span{color:var(--brand)} .sub{color:var(--muted);font-size:13px}
 main{padding:18px 22px;display:grid;grid-template-columns:1fr 360px;gap:18px}
 @media(max-width:1000px){main{grid-template-columns:1fr}}
 .card{background:#fff;border:1px solid var(--line);border-radius:10px;padding:14px 16px}
 h2{font-size:15px;margin:0 0 10px} .kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:14px}
 .kpi{background:#fff;border:1px solid var(--line);border-radius:10px;padding:12px}.kpi .m{font-size:12px;color:var(--muted);text-transform:uppercase;font-weight:700}
 .kpi .v{font-size:24px;font-weight:800;margin-top:4px}.kpi .s{font-size:12px;color:var(--muted)}
 .tabs{display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px}.tab{border:1px solid var(--line);background:#fff;border-radius:6px;padding:6px 10px;font-size:13px;cursor:pointer}
 .tab.on{background:var(--ink);color:#fff;border-color:var(--ink)} iframe{width:100%;height:1100px;border:1px solid var(--line);border-radius:8px;background:#fff}
 button{border:none;border-radius:6px;padding:8px 12px;font-weight:700;cursor:pointer;font-size:13px;margin:3px 0}
 .b1{background:var(--ink);color:#fff}.b2{background:#e2e8f0}.b3{background:var(--bad);color:#fff}.bev{background:var(--brand);color:#fff;width:100%}
 input{width:100%;padding:7px;border:1px solid var(--line);border-radius:6px;margin:4px 0}
 .job{border-top:1px solid var(--line);padding:7px 0;font-size:12.5px}.pill{display:inline-block;padding:1px 7px;border-radius:9px;font-weight:700;font-size:11px}
 .p-retrain{background:#fee2e2;color:var(--bad)}.p-skip{background:#dcfce7;color:var(--ok)}.p-cooldown{background:#fef3c7;color:var(--warn)}.p-run{background:#dbeafe;color:#1d4ed8}
 .muted{color:var(--muted)} a{color:#1d4ed8}
</style></head><body>
<header><div class="logo">evidently<span>.</span> Model Drift</div>
 <div class="sub">Live API traffic vs lakeFS reference <b id="ref"></b> · evaluated <span id="when"></span> ·
 <a href="http://127.0.0.1:8085" target="_blank">Evidently UI</a> · <a href="http://localhost:3005" target="_blank">Grafana</a></div></header>
<main>
 <section>
  <div class="kpis" id="kpis"></div>
  <div class="card"><div class="tabs" id="tabs"></div><iframe id="frame"></iframe></div>
 </section>
 <aside>
  <div class="card"><h2>Evidently</h2><button class="bev" onclick="go('/api/evidently/run')">▶ Run Evidently now</button>
   <div class="muted" style="font-size:12px">Recomputes data drift, prediction drift and regression/classification quality on the logged requests.</div></div>
  <div class="card" style="margin-top:14px"><h2>🔁 Model retraining</h2>
   <button class="b1" onclick="go('/api/retrain?mode=check')">Check &amp; retrain if needed</button>
   <button class="b2" onclick="go('/api/retrain?mode=dry-run')">Dry run (decide only)</button>
   <input id="reason" placeholder="Reason for forced retrain (required)">
   <button class="b3" onclick="force()">Retrain all models now</button>
   <div class="muted" style="font-size:12px">Rules: drift share &gt; 0.18 (≥200 requests), rolling MAE &gt; 1.2× champion (≥100 labelled), ≥500 new lakeFS rows; 7-day cooldown.
   Retrain = lakeFS branch → ClearML challengers → champion vs challenger. Promotion needs the <code>approved</code> tag.</div></div>
  <div class="card" style="margin-top:14px"><h2>Activity</h2><div id="jobs" class="muted">—</div></div>
 </aside>
</main>
<script>
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
let current=null;
async function j(u,o){const r=await fetch(u,o);const b=await r.json();if(!r.ok)throw new Error(b.detail||r.status);return b}
async function go(u){try{await j(u,{method:"POST"})}catch(e){alert(e.message)}load()}
function force(){const r=document.getElementById("reason").value;go("/api/retrain?mode=force&reason="+encodeURIComponent(r))}
async function load(){
 const s=await j("/api/status"); document.getElementById("ref").textContent=(s.reference_tag||"")+" @ "+(s.reference_commit||"").slice(0,12);
 document.getElementById("when").textContent=s.evaluated_at||"never";
 document.getElementById("kpis").innerHTML=Object.entries(s.models||{}).map(([k,v])=>{
  const d=v.drift_share??0,col=d>0.1818?"var(--bad)":d>0.1?"var(--warn)":"var(--ok)";
  const perf=v.mae!=null?`MAE ${v.mae.toFixed(1)}`:v.accuracy!=null?`accuracy ${(v.accuracy*100).toFixed(1)}%`:"pending labels";
  return `<div class="kpi"><div class="m">${esc(k)}</div><div class="v" style="color:${col}">${(d*100).toFixed(1)}% drift</div>
   <div class="s">${v.drifted_columns??0} drifted columns · ${esc(perf)} · n=${v.n}, labelled ${v.labelled}</div></div>`}).join("");
 const reps=await j("/reports"); if(!current&&reps.length)current=reps.find(r=>r.includes("drift"))||reps[0];
 document.getElementById("tabs").innerHTML=reps.map(r=>`<span class="tab ${r===current?"on":""}" onclick="show('${r}')">${esc(r.replace(".html","").replace("_"," · "))}</span>`).join("");
 const f=document.getElementById("frame"); if(current&&!f.src.endsWith(current))f.src="/reports/"+current;
 const jobs=(await j("/api/jobs")).jobs;
 document.getElementById("jobs").innerHTML=jobs.map(x=>{const st=x.running?"running":(x.decision||(x.kind==="evidently"?"done":"—"));
  return `<div class="job"><span class="pill ${x.running?"p-run":"p-"+esc(x.decision)}">${esc(st)}</span> <b>${esc(x.kind.replace("_"," "))}</b>
   <a href="/api/jobs/${esc(x.id)}/log" target="_blank">${esc(x.id.slice(0,15))}</a>
   ${x.reasons.length?"<br>"+x.reasons.map(esc).join("<br>"):""}${x.ignored.length?"<br><span class='muted'>"+x.ignored.map(esc).join("<br>")+"</span>":""}
   ${x.cooldown_until?"<br>cooldown until "+esc(x.cooldown_until):""}${x.lakefs_branch?"<br>lakeFS <code>"+esc(x.lakefs_branch)+"</code>":""}
   ${x.clearml_task_id?` · <a target="_blank" href="http://localhost:8080/projects/*/experiments/${esc(x.clearml_task_id)}/output/execution">ClearML</a>`:""}</div>`}).join("")||"No activity yet.";
}
function show(r){current=r;document.getElementById("frame").src="/reports/"+r;load()}
load(); setInterval(load,5000);
</script></body></html>"""
