"""
Mirror the real ClearML model registry + experiment results to DagsHub (MLflow registry UI).

ClearML stays the source of truth (serving, promotion and approval read ClearML only). This
script copies what already exists so the whole training story is visible on DagsHub:

  experiment  clearml/<model-name>     one run per ClearML model: params, metrics, ClearML tags,
                                       lakeFS commit, ClearML task, weights (model.pkl)
  registry    <model-name>             one version per ClearML model; stage + alias:
                                       production -> Production / @champion
                                       challenger -> Staging    / @challenger
                                       archived   -> Archived
  experiment  model-zoo/room-classifier  13 algorithms (CV + holdout + bootstrap) and learning
                                       curves (step = % of training data)
  experiment  lineage/pipeline         how the tools connect + reports (model card, Evidently,
                                       Deepchecks/Fairlearn summary, drift experiment, poster)

Privacy: the faculty roster (real names/emails), the prediction store and raw data are never
uploaded. Every file is scanned for roster emails / names / the roster email domain and refused on a match.

Usage:
  python scripts/dagshub/sync_registry.py --target local     # dry run into a local MLflow store
  DAGSHUB_USER_TOKEN=... python scripts/dagshub/sync_registry.py --target dagshub
Re-running is safe: runs are matched by ClearML model id / name and skipped if already synced.
"""

import argparse
import json
import os
import re
import shutil
import sys
import tempfile

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

OWNER, REPO = "AaravJagga7", "college-event-management-"
EMAIL_DOMAIN = b"rvce.edu.in"  # the faculty roster's email domain
NEVER_UPLOAD = ("data/faculty", "faculty_roster", "prediction", "serving/", ".db", ".sqlite")

REPORTS = [  # (path, artifact dir) - only aggregated results, no raw rows
    ("reports/models/model_card_approval.md", "model_card"),
    ("reports/model_zoo/summary.json", "model_zoo"),
    ("reports/model_zoo/algorithm_comparison.csv", "model_zoo"),
    ("reports/model_zoo/learning_curves.csv", "model_zoo"),
    ("reports/model_testing/summary.json", "model_testing"),
    ("reports/drift_degradation/summary.json", "drift_degradation"),
    ("reports/drift_degradation/mae_and_drift_vs_severity.png", "drift_degradation"),
    ("reports/drift_degradation/before_after.png", "drift_degradation"),
    ("reports/evidently_drift_report.html", "evidently"),
    ("docs/poster/rvce_mlops_poster.png", "poster"),
    ("docs/poster/rvce_mlops_poster.pdf", "poster"),
]

TOOLS = {
    "data_versioning": "lakeFS (repo rvce-event-data, branches/tags per training run)",
    "training_pipeline": "ClearML PipelineController 'event-models-training' (25 steps on clearml-agent)",
    "model_registry_source_of_truth": "ClearML Model Registry (staging/challenger/approved/production/archived tags)",
    "registry_mirror": "DagsHub MLflow registry (this page)",
    "experiment_comparison": "Aim (Optuna sweeps, model zoo)",
    "orchestration_lifecycle": "Dagster assets + beats_champion asset check + model_card asset",
    "drift_monitoring": "Evidently (reference tag vs serving traffic)",
    "model_testing": "Deepchecks + Fairlearn",
    "serving": "FastAPI inference service (champion + shadow challenger, /reload)",
    "metrics_dashboards": "Prometheus + Grafana",
    "logging": "structlog JSON -> Promtail -> Loki",
    "ci_cd": "Jenkins (JCasC) running the Jenkinsfile",
    "retraining_trigger": "ClearML TaskScheduler daily check (drift, MAE ratio, new rows, cooldown)",
}


def _roster_needles():
    """Byte strings that must never leave the machine: roster emails and full names."""
    import pandas as pd
    path = os.path.join(ROOT, "data/faculty/faculty_roster.csv")
    if not os.path.exists(path):
        return [EMAIL_DOMAIN]
    roster = pd.read_csv(path)
    cols = [c for c in roster.columns if "mail" in c.lower() or "name" in c.lower()]
    values = {str(v).strip() for c in cols for v in roster[c].dropna() if len(str(v).strip()) >= 8}
    return [EMAIL_DOMAIN] + sorted(v.encode() for v in values)


_NEEDLES = None


def safe_file(path: str) -> bool:
    """Refuse raw data / stores, and any file that contains a roster email, the roster domain or a roster name."""
    global _NEEDLES
    rel = os.path.relpath(path, ROOT)
    if any(s in rel for s in NEVER_UPLOAD) or not os.path.isfile(path):
        return False
    if _NEEDLES is None:
        _NEEDLES = _roster_needles()
    with open(path, "rb") as f:
        blob = f.read()
    hit = next((n for n in _NEEDLES if n in blob), None)
    if hit is not None:
        print(f"  refused (contains faculty roster data): {rel}")
        return False
    return True


def configure(target: str, local_dir: str) -> str:
    import mlflow
    if target == "dagshub":
        token = os.environ.get("DAGSHUB_USER_TOKEN")
        if not token:
            sys.exit("set DAGSHUB_USER_TOKEN (DagsHub -> User settings -> Tokens)")
        os.environ["MLFLOW_TRACKING_USERNAME"] = os.environ.get("DAGSHUB_USER", OWNER)
        os.environ["MLFLOW_TRACKING_PASSWORD"] = token
        uri = f"https://dagshub.com/{OWNER}/{REPO}.mlflow"
    else:
        os.makedirs(local_dir, exist_ok=True)
        uri = f"sqlite:///{os.path.join(local_dir, 'mlflow.db')}"
    mlflow.set_tracking_uri(uri)
    return uri


def experiment(name: str) -> str:
    import mlflow
    exp = mlflow.get_experiment_by_name(name)
    if exp is None:
        artifact_location = None
        if mlflow.get_tracking_uri().startswith("sqlite"):
            artifact_location = "file://" + os.path.join(os.path.dirname(mlflow.get_tracking_uri()[10:]), "artifacts", name.replace("/", "_"))
        return mlflow.create_experiment(name, artifact_location=artifact_location)
    return exp.experiment_id


def existing(client, exp_id: str, key: str, value: str):
    runs = client.search_runs([exp_id], filter_string=f"tags.{key} = '{value}'", max_results=1)
    return runs[0] if runs else None


def stage_of(tags):
    if "production" in tags:
        return "Production", "champion"
    if "archived" in tags:
        return "Archived", None
    if "challenger" in tags:
        return "Staging", "challenger"
    return "None", None


def sync_registry(client, project: str, limit: int):
    import mlflow
    from clearml import Model
    models = Model.query_models(project_name=project, max_results=limit, include_archived=True)
    models.sort(key=lambda m: m.get_metadata("registered_at") or "")  # oldest first -> version numbers in order
    print(f"ClearML registry: {len(models)} models in '{project}'")
    aliases, summary = {}, []
    for m in models:
        exp_id = experiment(f"clearml/{m.name}")
        tags = list(m.tags or [])
        stage, alias = stage_of(tags)
        run = existing(client, exp_id, "clearml_model_id", m.id)
        if run is None:
            metrics = json.loads(m.get_metadata("metrics") or "{}")
            params = json.loads(m.get_metadata("params") or "{}")
            lakefs = m.get_metadata("lakefs_commit") or ""
            task_id = m.get_metadata("clearml_task_id") or ""
            with mlflow.start_run(experiment_id=exp_id, run_name=f"{m.name} {m.id[:8]}") as r:
                mlflow.set_tags({
                    "clearml_model_id": m.id, "clearml_tags": ",".join(tags), "clearml_task_id": task_id,
                    "lakefs_commit": lakefs, "lakefs_repository": m.get_metadata("lakefs_repository") or "",
                    "registered_at": m.get_metadata("registered_at") or "", "stage": stage,
                    "source_of_truth": "ClearML", "mlflow.note.content": m.comment or "",
                })
                flat = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in params.items()}
                mlflow.log_params({k[:250]: str(v)[:500] for k, v in flat.items()})
                mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
                weights = m.get_local_copy()
                if weights and safe_file(weights):
                    with tempfile.TemporaryDirectory() as tmp:
                        dst = os.path.join(tmp, "model.pkl")
                        shutil.copy(weights, dst)
                        mlflow.log_artifact(dst, artifact_path="model")
                run_id, artifact_uri = r.info.run_id, r.info.artifact_uri
            try:
                client.get_registered_model(m.name)
            except Exception:
                client.create_registered_model(m.name, description=f"Mirror of ClearML registry model '{m.name}' (project {project}).")
            mv = client.create_model_version(m.name, source=f"{artifact_uri}/model", run_id=run_id,
                                             tags={"clearml_model_id": m.id, "clearml_tags": ",".join(tags), "lakefs_commit": lakefs})
            try:
                if stage != "None":
                    client.transition_model_version_stage(m.name, mv.version, stage)
            except Exception as e:  # stages are deprecated in newer MLflow servers; aliases below still apply
                print(f"  stage not set ({type(e).__name__})")
            version = mv.version
            print(f"  synced {m.name} {m.id[:8]} -> v{version} [{stage}]")
        else:
            versions = client.search_model_versions(f"name = '{m.name}' and run_id = '{run.info.run_id}'")
            version = versions[0].version if versions else None
        if alias and version:
            aliases[(m.name, alias)] = version  # newest wins (models are sorted oldest first)
        summary.append((m.name, m.id[:8], stage, version))
    for (name, alias), version in aliases.items():
        try:
            client.set_registered_model_alias(name, alias, version)
            print(f"  alias {name}@{alias} -> v{version}")
        except Exception as e:
            print(f"  alias not supported by server ({type(e).__name__}); stage is set instead")
    return summary


def sync_model_zoo(client):
    import mlflow
    import pandas as pd
    algo_csv = os.path.join(ROOT, "reports/model_zoo/algorithm_comparison.csv")
    curve_csv = os.path.join(ROOT, "reports/model_zoo/learning_curves.csv")
    if not os.path.exists(algo_csv):
        print("model zoo: no results yet (run python -m mlops_clearml.model_zoo)")
        return
    summary = json.load(open(os.path.join(ROOT, "reports/model_zoo/summary.json")))
    exp_id = experiment("model-zoo/room-classifier")
    algos = pd.read_csv(algo_csv)
    curves = pd.read_csv(curve_csv) if os.path.exists(curve_csv) else None
    for _, row in algos.iterrows():
        name = row["model"]
        if existing(client, exp_id, "algorithm", name):
            continue
        with mlflow.start_run(experiment_id=exp_id, run_name=name):
            mlflow.set_tags({"algorithm": name, "lakefs_commit": summary["lakefs_commit"],
                             "best_non_champion": str(name == summary["best_non_champion"]),
                             "champion_config": str("champion" in name)})
            mlflow.log_params({"train_rows": summary["train_rows"], "holdout_rows": summary["holdout_rows"], "cv_folds": 5})
            mlflow.log_metrics({k: float(row[k]) for k in algos.columns if k not in ("model", "significantly_better")})
            if curves is not None:
                sub = curves[curves["model"] == name]
                metric_cols = [c for c in sub.columns if c not in ("model", "fraction", "n_train", "repeat")]
                for frac, g in sub.groupby("fraction"):
                    step = int(round(float(frac) * 100))
                    mlflow.log_metrics({f"curve_{c}": float(g[c].mean()) for c in metric_cols
                                        if pd.api.types.is_numeric_dtype(g[c])}, step=step)
    print(f"model zoo: {len(algos)} algorithm runs")


def sync_lineage(client, uri: str, registry_summary):
    import mlflow
    exp_id = experiment("lineage/pipeline")
    zoo = os.path.join(ROOT, "reports/model_zoo/summary.json")
    zoo_summary = json.load(open(zoo)) if os.path.exists(zoo) else {}
    lines = ["# RVCE Event Intelligence: how the tools connect", "",
             "lakeFS commit -> ClearML pipeline (train, validate, compare) -> ClearML registry "
             "(challenger -> comparison gates -> human approval -> production) -> FastAPI serving "
             "(champion + shadow challenger) -> Prometheus/Grafana/Loki + Evidently drift -> "
             "daily retraining trigger -> new lakeFS branch -> pipeline again. Dagster runs the same "
             "lifecycle for the approval model; Aim holds sweep/zoo comparisons; Jenkins runs CI.", "",
             "| Role | Tool |", "|---|---|"] + [f"| {k.replace('_', ' ')} | {v} |" for k, v in TOOLS.items()]
    lines += ["", "## Registry snapshot (ClearML -> DagsHub)", "", "| model | ClearML id | stage | DagsHub version |", "|---|---|---|---|"]
    lines += [f"| {n} | {i} | {s} | {v} |" for n, i, s, v in registry_summary]
    if zoo_summary:
        rt = zoo_summary.get("retraining_trigger", {})
        lines += ["", "## Model zoo (room classifier)", "",
                  f"Best non-champion: {zoo_summary.get('best_non_champion')} (holdout ROC-AUC "
                  f"{zoo_summary.get('best_holdout_auc', 0):.4f} vs champion {zoo_summary.get('champion_holdout_auc', 0):.4f}); "
                  f"significantly better: {zoo_summary.get('significantly_better_than_champion') or 'none'}.",
                  f"Learning curve: {rt.get('advice', '')}"]
    with mlflow.start_run(experiment_id=exp_id, run_name="pipeline lineage snapshot"):
        mlflow.set_tags({f"tool.{k}": v for k, v in TOOLS.items()})
        mlflow.set_tag("mlflow.note.content", "\n".join(lines))
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "lineage.md")
            open(p, "w").write("\n".join(lines))
            mlflow.log_artifact(p)
        for rel, folder in REPORTS:
            path = os.path.join(ROOT, rel)
            if safe_file(path):
                mlflow.log_artifact(path, artifact_path=folder)
        with open(os.path.join(ROOT, "configs/clearml/pipeline.yaml")) as f:
            cfg = yaml.safe_load(f)
        mlflow.log_dict({k: cfg.get(k) for k in ("promotion", "comparison", "retraining")}, "config/gates_and_triggers.json")
    print("lineage: snapshot run with reports")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--target", choices=["local", "dagshub"], default="local")
    p.add_argument("--local-dir", default=os.path.join(ROOT, ".mlflow-dagshub-preview"))
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--skip-zoo", action="store_true")
    a = p.parse_args(argv)
    from mlflow.tracking import MlflowClient
    uri = configure(a.target, a.local_dir)
    print(f"MLflow tracking: {uri if a.target == 'local' else uri.split('://')[1]}")
    with open(os.path.join(ROOT, "configs/clearml/pipeline.yaml")) as f:
        project = yaml.safe_load(f)["clearml"]["project"]
    client = MlflowClient()
    summary = sync_registry(client, project, a.limit)
    if not a.skip_zoo:
        sync_model_zoo(client)
    sync_lineage(client, uri, summary)
    if a.target == "dagshub":
        print(f"\nRegistry:    https://dagshub.com/{OWNER}/{REPO}/models\n"
              f"Experiments: https://dagshub.com/{OWNER}/{REPO}/experiments")


if __name__ == "__main__":
    main()
