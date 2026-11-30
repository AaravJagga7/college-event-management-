"""
Serving monitor: Evidently drift + regression performance on the inference service's logged
predictions (SQLite store, ground truth joined on request_id) vs the lakeFS reference tag.
Writes reports/serving/drift_status.json (read by the service -> Prometheus drift gauges),
Evidently HTML reports, and logs the run to ClearML.

  python -m mlops_clearml.serving_monitor [--no-clearml] [--db reports/serving/predictions.sqlite]
"""

import argparse
import json
import os
from datetime import datetime, timezone


from mlops_clearml.config import PROJECT_ROOT, load_config

OUT = os.path.join(PROJECT_ROOT, "reports", "serving")


def run(db_path: str, tag: str = "reference-v1", use_clearml: bool = True) -> dict:
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift
    from evidently.presets import DataDriftPreset
    from feature_engineering import extract_features
    from inference_service.store import PredictionStore
    from mlops_clearml import lakefs_io, modeling, registry
    from mlops_clearml.drift_experiment import evidently_regression
    from mlops_lifecycle.governance import extract_drift_summary

    cfg = load_config()
    client = lakefs_io.make_client()
    repo = cfg["lakefs"]["repository"]
    commit = client.tags_api.get_tag(repository=repo, tag=tag).commit_id
    feats = extract_features(lakefs_io.read_csv(client, repo, commit, cfg["lakefs"]["raw_path"])).reset_index(drop=True)
    store = PredictionStore(db_path, read_only=True)
    task = None
    if use_clearml:
        from clearml import Task
        task = Task.init(project_name=cfg["clearml"]["project"], task_name="serving-monitor", task_type=Task.TaskTypes.monitor,
                         reuse_last_task_id=False)
        task.add_tags([f"lakefs:{commit[:12]}", tag])

    status = {"evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "reference_tag": tag,
              "reference_commit": commit, "models": {}}
    os.makedirs(os.path.join(OUT, "evidently"), exist_ok=True)
    for key, spec in cfg["models"].items():
        current = store.frame(key)
        if not current.empty:  # budget/room requests also log their internal attendance call: count each booking once
            current = current[current["endpoint"] == f"/predict/{key}"]
            # identical requests (same input_hash, e.g. retries or replays) are counted once: duplicates make
            # K-S / chi-square tests report drift on unchanged data. Keep the newest, preferring rows with labels.
            current = (current.assign(_lab=current["actual"].notna()).sort_values(["_lab", "ts"])
                       .drop_duplicates("input_hash", keep="last").drop(columns="_lab").reset_index(drop=True))
        if current.empty:
            status["models"][key] = {"n": 0, "drift_share": None}
            continue
        champ = registry.find_champion(cfg["clearml"]["project"], spec["model_name"])
        model = registry.load_weights(champ)
        cols = list(model.feature_names_in_)
        train_idx = modeling.split(feats, spec, cfg["split"]["test_size"], cfg["split"]["random_state"])[0].index
        ref = feats.loc[train_idx].copy()
        ref["prediction"] = model.predict_proba(ref[cols])[:, 1] if spec["kind"] == "classification" else model.predict(ref[cols])
        ref["target"] = ref[spec["target"]]
        cur = current.rename(columns={"actual": "target"})
        entry = {"n": int(len(cur)), "labelled": int(cur["target"].notna().sum())}
        if spec["kind"] == "regression" and entry["labelled"] >= 30:
            summary, snap = evidently_regression(ref, cur.dropna(subset=["target"]), cols)
            entry.update({k: summary[k] for k in ("mae", "rmse", "r2")})
            drift_summary, drift_snap = evidently_regression(ref, cur.fillna({"target": cur["prediction"]}), cols)
            entry.update(drift_share=drift_summary["drift_share"], drifted_columns=drift_summary["drifted_columns"],
                         drifted_features=drift_summary["drifted_features"],
                         prediction_drift_pvalue=drift_summary["prediction_drift_pvalue"])
            snap.save_html(os.path.join(OUT, "evidently", f"{key}_performance.html"))
        else:
            dd = DataDefinition(numerical_columns=cols + ["prediction"])
            stat = {"num_method": "ks", "cat_method": "chisquare"} if len(cur) < 1000 else {}
            drift_snap = Report([DataDriftPreset(columns=cols, **stat), ValueDrift(column="prediction")]).run(
                Dataset.from_pandas(cur[cols + ["prediction"]], data_definition=dd),
                Dataset.from_pandas(ref[cols + ["prediction"]], data_definition=dd))
            s = extract_drift_summary(drift_snap.dict())
            entry.update(drift_share=s["drift_share"], drifted_columns=s["drifted_columns"])
            if spec["kind"] == "classification" and entry["labelled"]:
                lab = cur.dropna(subset=["target"])
                entry["accuracy"] = float(((lab["prediction"] >= 0.5).astype(int) == lab["target"]).mean())
        drift_snap.save_html(os.path.join(OUT, "evidently", f"{key}_drift.html"))
        try:  # Evidently UI (evidently ui --workspace evidently_workspace)
            from mlops_lifecycle.monitoring import save_to_workspace
            snaps = {"drift": drift_snap, **({"performance": snap} if spec["kind"] == "regression" and entry["labelled"] >= 30 else {})}
            save_to_workspace(os.path.join(PROJECT_ROOT, "evidently_workspace"), f"rvce-serving-{key}", snaps,
                              status["evaluated_at"].replace(":", ""))
        except Exception as exc:
            print(f"evidently workspace notice ({key}): {exc}")
        status["models"][key] = entry
        if task is not None:
            for k, v in entry.items():
                if isinstance(v, (int, float)) and v is not None:
                    task.get_logger().report_single_value(f"{key}_{k}", v)

    with open(os.path.join(OUT, "drift_status.json"), "w") as f:
        json.dump(status, f, indent=2, default=str)
    if task is not None:
        task.upload_artifact("drift_status.json", os.path.join(OUT, "drift_status.json"))
        for fname in os.listdir(os.path.join(OUT, "evidently")):
            task.upload_artifact(f"evidently/{fname}", os.path.join(OUT, "evidently", fname))
        for img_name in ("data_drift.png", "model_drift.png"):
            img_path = os.path.join(PROJECT_ROOT, "all_images", img_name)
            if os.path.isfile(img_path):
                task.upload_artifact(f"drift_images/{img_name}", img_path)
                task.get_logger().report_image("drift", img_name.replace(".png", ""), iteration=0, local_path=img_path)
        other_csv = os.path.join(PROJECT_ROOT, "other_semester_event_data.csv")
        if os.path.isfile(other_csv):
            task.upload_artifact("other_semester_event_data.csv", other_csv)
        task.close()
    return status


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--db", default=os.path.join(OUT, "predictions.sqlite"))
    p.add_argument("--tag", default="reference-v1")
    p.add_argument("--no-clearml", action="store_true")
    args = p.parse_args(argv)
    print(json.dumps(run(args.db, args.tag, not args.no_clearml), indent=1, default=str))


if __name__ == "__main__":
    main()
