"""
ClearML pipeline steps.

Each function becomes its own ClearML task (PipelineController.add_function_step).
ClearML serializes only the function body, so every step imports inside itself and
puts the project on sys.path via RVCE_PROJECT_ROOT (set by pipeline.py for local
runs and by scripts/clearml/start_agents.sh for agents).

Every step records the lakeFS commit as a task parameter (``lakefs/commit_id``)
and a task tag (``lakefs:<commit12>``).
"""


def load_data(lakefs_repository: str, lakefs_ref: str, raw_path: str, processed_path: str):
    """Resolve the lakeFS ref to an immutable commit and read the raw (+ processed) data at that commit."""
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from clearml import Task
    from mlops_clearml import lakefs_io

    client = lakefs_io.make_client()
    ref = lakefs_io.resolve_ref(client, lakefs_repository, lakefs_ref)
    commit = ref["commit_id"]
    raw_df = lakefs_io.read_csv(client, lakefs_repository, commit, raw_path)
    try:
        processed_df = lakefs_io.read_csv(client, lakefs_repository, commit, processed_path)
    except Exception:  # processed snapshot is optional
        processed_df = None

    task = Task.current_task()
    if task is not None:
        task.set_parameters({"lakefs/repository": lakefs_repository, "lakefs/ref": lakefs_ref, "lakefs/commit_id": commit,
                             "lakefs/commit_message": ref["message"],
                             "lakefs/raw_uri": lakefs_io.lakefs_uri(lakefs_repository, commit, raw_path)})
        task.add_tags([f"lakefs:{commit[:12]}"])
        log = task.get_logger()
        log.report_single_value("raw_rows", len(raw_df))
        log.report_single_value("raw_columns", raw_df.shape[1])
        log.report_table("raw data sample", "head", iteration=0, table_plot=raw_df.head(20))
    print(f"lakeFS {lakefs_repository}@{lakefs_ref} -> commit {commit[:12]}: {len(raw_df)} rows")
    return raw_df, processed_df, commit


def validate_data(raw_df, lakefs_commit: str):
    """Schema / domain / integrity checks; fails the pipeline on any violation."""
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    import pandas as pd
    from clearml import Task
    from mlops_clearml.validation import validate_raw

    report = validate_raw(raw_df)
    task = Task.current_task()
    if task is not None:
        task.set_parameters({"lakefs/commit_id": lakefs_commit})
        task.add_tags([f"lakefs:{lakefs_commit[:12]}"])
        log = task.get_logger()
        log.report_table("validation", "checks", iteration=0, table_plot=pd.DataFrame(report["checks"]))
        log.report_single_value("checks_failed", sum(not c["passed"] for c in report["checks"]))
        log.report_single_value("accept_rate", report.get("accept_rate", 0.0))
    failed = [c for c in report["checks"] if not c["passed"]]
    if failed:
        raise ValueError(f"data validation failed: {[(c['check'], c['detail']) for c in failed]}")
    print(f"validation passed: {len(report['checks'])} checks")
    return raw_df


def build_features(raw_df, processed_df, lakefs_commit: str):
    """Run the existing feature engineering (feature_engineering.extract_features) and cross-check the lakeFS snapshot."""
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    import pandas as pd
    from clearml import Task
    from feature_engineering import extract_features

    features = extract_features(raw_df).reset_index(drop=True)
    matches = None
    if processed_df is not None:
        try:
            pd.testing.assert_frame_equal(features, processed_df.reset_index(drop=True), check_dtype=False)
            matches = True
        except AssertionError:
            matches = False
    task = Task.current_task()
    if task is not None:
        task.set_parameters({"lakefs/commit_id": lakefs_commit})
        task.add_tags([f"lakefs:{lakefs_commit[:12]}"])
        log = task.get_logger()
        log.report_single_value("feature_columns", features.shape[1])
        log.report_single_value("null_values", int(features.isnull().sum().sum()))
        if matches is not None:
            log.report_single_value("matches_lakefs_processed_snapshot", int(matches))
        log.report_table("feature summary", "describe", iteration=0, table_plot=features.describe().T.round(3).reset_index())
        for target in ("TARGET_registers", "TARGET_budget"):
            log.report_histogram(f"target distribution", target, iteration=0,
                                 values=pd.cut(features[target], 30).value_counts(sort=False).tolist(),
                                 xlabels=[f"{iv.left:.0f}" for iv in pd.cut(features[target], 30).cat.categories])
    if matches is False:
        print("WARNING: recomputed features differ from processed/features_ready.csv at this lakeFS commit")
    print(f"features: {features.shape}")
    return features


def train_model(features_df, model_key: str, lakefs_commit: str):
    """Train one model (attendance | budget | room) with its configured estimator + params."""
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from clearml import Task
    from mlops_clearml.config import load_config
    from mlops_clearml import modeling

    cfg = load_config()
    spec = cfg["models"][model_key]
    model, train_metrics, sizes = modeling.train(features_df, spec, cfg["split"]["test_size"], cfg["split"]["random_state"])
    task = Task.current_task()
    if task is not None:
        task.set_parameters({"lakefs/commit_id": lakefs_commit, "model/name": spec["model_name"],
                             "model/estimator": spec["estimator"], "model/target": spec["target"],
                             **{f"hyperparams/{k}": v for k, v in spec["params"].items()}})
        task.add_tags([f"lakefs:{lakefs_commit[:12]}", model_key])
        log = task.get_logger()
        for name, value in train_metrics.items():
            log.report_scalar("train", name, value=value, iteration=0)
        for name, value in sizes.items():
            log.report_single_value(name, value)
        fig = modeling.importance_figure(model, f"{spec['model_name']} feature importance")
        if fig:
            log.report_plotly("feature importance", spec["model_name"], iteration=0, figure=fig)
        if hasattr(model, "train_score_"):  # boosting: per-stage training loss
            for i, loss in enumerate(model.train_score_):
                log.report_scalar("boosting", "train_loss", value=float(loss), iteration=i)
    print(f"{model_key}: trained {spec['estimator']} on {sizes['n_train']} rows; train {train_metrics}")
    return model


def evaluate_model(features_df, model, model_key: str, lakefs_commit: str):
    """Held-out metrics, per-category slice metrics and diagnostic plots."""
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from clearml import Task
    from mlops_clearml.config import load_config
    from mlops_clearml import modeling

    cfg = load_config()
    spec = cfg["models"][model_key]
    _, X_te, _, y_te = modeling.split(features_df, spec, cfg["split"]["test_size"], cfg["split"]["random_state"])
    metrics = modeling.evaluate_model(model, X_te, y_te, spec["kind"])
    slices = modeling.slice_metrics(model, X_te, y_te, spec["kind"])
    task = Task.current_task()
    if task is not None:
        task.set_parameters({"lakefs/commit_id": lakefs_commit, "model/name": spec["model_name"]})
        task.add_tags([f"lakefs:{lakefs_commit[:12]}", model_key])
        log = task.get_logger()
        for name, value in metrics.items():
            log.report_scalar("holdout", name, value=value, iteration=0)
            log.report_single_value(f"holdout_{name}", value)
        if len(slices):
            log.report_table("slice metrics", "event category", iteration=0, table_plot=slices.round(4))
        if spec["kind"] == "classification":
            fig = modeling.classification_figure(y_te, model.predict_proba(X_te[list(model.feature_names_in_)])[:, 1],
                                                 f"{spec['model_name']} held-out")
        else:
            fig = modeling.regression_figure(y_te, model.predict(X_te[list(model.feature_names_in_)]),
                                             f"{spec['model_name']} held-out")
        log.report_plotly("evaluation", spec["model_name"], iteration=0, figure=fig)
    print(f"{model_key}: held-out {metrics}")
    return {"metrics": metrics, "slices": slices.to_dict("records")}


def register_model(features_df, model, evaluation: dict, model_key: str, lakefs_commit: str, lakefs_repository: str,
                   promotion_mode: str = ""):
    """
    Register in the ClearML Model Registry (tags: staging, lakefs:<commit>). The first model of a name is
    promoted (bootstrap). Otherwise, in `challenger` mode the model is tagged `challenger` and the
    compare_<model> step + human approval decide; in `auto` mode it is promoted if it beats the champion.
    """
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from clearml import Task
    from mlops_clearml.config import load_config
    from mlops_clearml import modeling, registry

    cfg = load_config()
    spec = cfg["models"][model_key]
    project = cfg["clearml"]["project"]
    metrics = evaluation["metrics"]

    in_production = registry.production_models(project, spec["model_name"])
    champion = in_production[0] if in_production else None
    champion_metrics = None
    if champion is not None:
        _, X_te, _, y_te = modeling.split(features_df, spec, cfg["split"]["test_size"], cfg["split"]["random_state"])
        try:  # re-score the champion on THIS run's held-out set (same data, fair comparison)
            champion_metrics = modeling.evaluate_model(registry.load_weights(champion), X_te, y_te, spec["kind"])
        except Exception as exc:
            print(f"champion re-scoring failed ({exc}); using its recorded metrics")
            champion_metrics = registry.champion_metrics(champion)
    better, reason = modeling.is_better(metrics, champion_metrics, spec)

    task = Task.current_task()
    tags = [registry.STAGING, f"lakefs:{lakefs_commit[:12]}"]
    new_model = registry.register_model(
        task, model, model_name=spec["model_name"], metrics=metrics, lakefs_commit=lakefs_commit,
        lakefs_repository=lakefs_repository, params=spec["params"], tags=tags,
        comment=f"{spec['estimator']} trained on lakeFS {lakefs_repository}@{lakefs_commit[:12]}. {reason}",
        project=project)

    mode = promotion_mode or cfg["promotion"].get("mode", "challenger")
    if champion is None:  # bootstrap: the first model of a name becomes production
        registry.promote(new_model, None, reason=reason)
        decision = "promoted"
    elif mode == "challenger":  # never promote here: compare_<model> gates it, a human approves it
        registry.mark_challenger(new_model, registry.challenger_models(project, spec["model_name"]))
        decision = "challenger"
    elif better:  # legacy auto mode
        registry.promote(new_model, champion, reason=reason, other_production=in_production[1:])
        decision = "promoted"
    else:
        decision = "kept-in-staging"

    registry.assign_project(new_model, project)  # again after tag edits: a tag update can reset the model's project
    if task is not None:
        task.set_parameters({"lakefs/commit_id": lakefs_commit, "model/name": spec["model_name"],
                             "registry/decision": decision, "registry/model_id": new_model.id,
                             "registry/champion_id": champion.id if champion is not None else ""})
        task.add_tags([f"lakefs:{lakefs_commit[:12]}", model_key, decision])
        log = task.get_logger()
        log.report_text(reason)
        metric = spec["primary_metric"]
        log.report_single_value(f"challenger_{metric}", metrics[metric])
        if champion_metrics:
            log.report_single_value(f"champion_{metric}", champion_metrics[metric])
    print(f"{model_key}: {decision} — {reason}")
    return {"model_id": new_model.id, "decision": decision, "reason": reason,
            "champion_id": champion.id if champion is not None else None, "metrics": metrics}


def compare_challenger(registration: dict, model_key: str):
    """Champion vs challenger gates (mlops_clearml/compare.py) for the model this run registered."""
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from clearml import Task
    from mlops_clearml import compare

    if registration.get("decision") != "challenger":
        print(f"{model_key}: nothing to compare ({registration.get('decision')})")
        return {"skipped": True, "decision": registration.get("decision")}
    summary = compare.run(model_key, registration["model_id"], task=Task.current_task(), create_task=False)
    compare.print_summary(summary)
    return {k: summary[k] for k in ("passed", "gates", "metrics", "bootstrap")} | {"challenger_id": registration["model_id"]}
