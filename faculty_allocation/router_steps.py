"""ClearML pipeline steps for the event -> department router (separate model from the faculty ranker)."""


def load_router_data(lakefs_repository: str, lakefs_ref: str):
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from clearml import Task
    from mlops_clearml import lakefs_io
    from mlops_clearml.config import load_config

    path = load_config()["faculty"]["lakefs"]["college_events_path"]
    client = lakefs_io.make_client()
    commit = lakefs_io.resolve_ref(client, lakefs_repository, lakefs_ref)["commit_id"]
    events = lakefs_io.read_csv(client, lakefs_repository, commit, path)
    task = Task.current_task()
    if task is not None:
        task.set_parameters({"lakefs/commit_id": commit, "lakefs/ref": lakefs_ref})
        task.add_tags([f"lakefs:{commit[:12]}", "router"])
        task.get_logger().report_single_value("events_synthetic", len(events))
        task.get_logger().report_table("events per department", "college events", iteration=0,
                                       table_plot=events["department"].value_counts().rename_axis("department").reset_index())
    print(f"router data @ {commit[:12]}: {len(events)} events")
    return events, commit


def train_router(events, lakefs_commit: str):
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from clearml import Task
    from faculty_allocation import event_router as er
    from mlops_clearml.config import load_config

    rcfg = load_config()["event_router"]
    train, _ = er.time_split(events, rcfg["test_fraction"])
    model = er.train(train, rcfg["params"])
    task = Task.current_task()
    if task is not None:
        task.set_parameters({"lakefs/commit_id": lakefs_commit, "model/estimator": rcfg["estimator"],
                             **{f"hyperparams/{k}": v for k, v in rcfg["params"].items()}})
        task.add_tags([f"lakefs:{lakefs_commit[:12]}", "router"])
        task.get_logger().report_single_value("train_events", len(train))
    print(f"router trained on {len(train)} events")
    return model


def evaluate_router(events, model, lakefs_commit: str):
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    import pandas as pd
    from clearml import Task
    from faculty_allocation import event_router as er
    from mlops_clearml.config import load_config

    _, test = er.time_split(events, load_config()["event_router"]["test_fraction"])
    res = er.evaluate(model, test)
    task = Task.current_task()
    if task is not None:
        task.set_parameters({"lakefs/commit_id": lakefs_commit})
        task.add_tags([f"lakefs:{lakefs_commit[:12]}", "router"])
        log = task.get_logger()
        for k in ("accuracy", "macro_f1", "top2_accuracy", "mean_confidence", "accuracy_borrowed_topic"):
            if res[k] is not None:
                log.report_scalar("holdout", k, value=res[k], iteration=0)
                log.report_single_value(k, res[k])
        log.report_table("holdout", "per department", iteration=0, table_plot=pd.DataFrame(res["per_department"]))
    print(f"router holdout: acc {res['accuracy']:.3f} macro-F1 {res['macro_f1']:.3f} top-2 {res['top2_accuracy']:.3f}")
    return {"metrics": {k: res[k] for k in ("accuracy", "macro_f1", "top2_accuracy")}}


def register_router(model, evaluation: dict, lakefs_commit: str, lakefs_repository: str, promotion_mode: str = ""):
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from clearml import Task
    from mlops_clearml import registry
    from mlops_clearml.config import load_config

    cfg = load_config()
    rcfg, project = cfg["event_router"], cfg["clearml"]["project"]
    mode = promotion_mode or cfg["promotion"].get("mode", "challenger")
    champion = registry.find_champion(project, rcfg["model_name"])
    task = Task.current_task()
    new = registry.register_model(task, model, model_name=rcfg["model_name"], metrics=evaluation["metrics"],
                                  lakefs_commit=lakefs_commit, lakefs_repository=lakefs_repository, params=rcfg["params"],
                                  tags=[registry.STAGING, f"lakefs:{lakefs_commit[:12]}"], project=project,
                                  comment=f"{rcfg['estimator']} routing events to departments; lakeFS {lakefs_commit[:12]}")
    if champion is None:
        registry.promote(new, None, reason="first event router (bootstrap)")
        decision = "promoted"
    elif mode == "challenger":
        registry.mark_challenger(new, registry.challenger_models(project, rcfg["model_name"]))
        decision = "challenger"
    else:
        better = evaluation["metrics"]["macro_f1"] >= (registry.champion_metrics(champion) or {}).get("macro_f1", 0) * (1 + rcfg["min_relative_improvement"])
        if better:
            registry.promote(new, champion, reason="auto mode: macro-F1 improved")
        decision = "promoted" if better else "kept-in-staging"
    registry.assign_project(new, project)  # again after tag edits
    if task is not None:
        task.set_parameters({"lakefs/commit_id": lakefs_commit, "registry/decision": decision, "registry/model_id": new.id})
        task.add_tags([f"lakefs:{lakefs_commit[:12]}", "router", decision])
    print(f"router: {decision} ({new.id})")
    return {"model_id": new.id, "decision": decision}


def compare_router(registration: dict, events):
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    import json
    import pandas as pd
    from clearml import Model, Task
    from faculty_allocation import event_router as er
    from mlops_clearml import registry
    from mlops_clearml.config import load_config

    if registration.get("decision") != "challenger":
        print(f"router: nothing to compare ({registration.get('decision')})")
        return {"skipped": True}
    cfg = load_config()
    rcfg = cfg["event_router"]
    champion = registry.find_champion(cfg["clearml"]["project"], rcfg["model_name"])
    challenger = Model(registration["model_id"])
    _, test = er.time_split(events, rcfg["test_fraction"])
    res = er.compare(registry.load_weights(champion), registry.load_weights(challenger), test, rcfg)
    task = Task.current_task()
    if task is not None:
        task.get_logger().report_table("comparison", "gates", iteration=0, table_plot=pd.DataFrame(
            [{**g, "value": json.dumps(g["value"], default=str)[:200]} for g in res["gates"]]))
    challenger.set_metadata("comparison_passed", str(res["passed"]).lower())
    challenger.set_metadata("comparison_task_id", task.id if task is not None else "")
    if res["passed"]:
        registry.set_tags(challenger, add=[registry.COMPARISON_PASSED, registry.PENDING], remove=[registry.COMPARISON_FAILED])
    else:
        registry.set_tags(challenger, add=[registry.COMPARISON_FAILED], remove=[registry.COMPARISON_PASSED, registry.PENDING])
    print(f"router comparison: {'PASSED' if res['passed'] else 'FAILED'} {[(g['gate'], g['passed']) for g in res['gates']]}")
    return {"passed": res["passed"], "gates": res["gates"]}
