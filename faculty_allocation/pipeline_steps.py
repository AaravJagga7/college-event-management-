"""
ClearML pipeline steps for the faculty-allocation ranker (added to mlops_clearml/pipeline.py):

  load_faculty_data (lakeFS commit) -> train_faculty -> evaluate_faculty -> register_faculty -> compare_faculty

Each step is its own ClearML task, records the lakeFS commit (parameter + tag), and imports the project
via RVCE_PROJECT_ROOT (same convention as mlops_clearml/steps.py).
"""


def load_faculty_data(lakefs_repository: str, lakefs_ref: str):
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from clearml import Task
    from mlops_clearml import lakefs_io
    from mlops_clearml.config import load_config

    f = load_config()["faculty"]["lakefs"]
    client = lakefs_io.make_client()
    commit = lakefs_io.resolve_ref(client, lakefs_repository, lakefs_ref)["commit_id"]
    roster = lakefs_io.read_csv(client, lakefs_repository, commit, f["roster_path"])
    profiles = lakefs_io.read_csv(client, lakefs_repository, commit, f["profiles_path"])
    events = lakefs_io.read_csv(client, lakefs_repository, commit, f["events_path"])
    task = Task.current_task()
    if task is not None:
        task.set_parameters({"lakefs/commit_id": commit, "lakefs/ref": lakefs_ref})
        task.add_tags([f"lakefs:{commit[:12]}", "faculty"])
        log = task.get_logger()
        log.report_single_value("faculty_real", len(roster))
        log.report_single_value("departments", roster["Department / Programme"].nunique())
        log.report_single_value("events_synthetic", len(events))
        log.report_table("faculty per department", "roster", iteration=0,
                         table_plot=roster["Department / Programme"].value_counts().rename_axis("department").reset_index())
    print(f"faculty data @ {commit[:12]}: {len(roster)} faculty, {len(events)} events")
    return roster, profiles, events, commit


def train_faculty(roster, profiles, events, lakefs_commit: str):
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from clearml import Task
    from faculty_allocation import core
    from mlops_clearml.config import load_config

    fcfg = load_config()["faculty"]
    pairs = core.build_training_pairs(core.load_roster_frame(roster), profiles, events)
    train, _ = core.time_split(pairs, fcfg["test_fraction"])
    model = core.train(train, fcfg["params"])
    task = Task.current_task()
    if task is not None:
        task.set_parameters({"lakefs/commit_id": lakefs_commit, "model/estimator": fcfg["estimator"],
                             **{f"hyperparams/{k}": v for k, v in fcfg["params"].items()}})
        task.add_tags([f"lakefs:{lakefs_commit[:12]}", "faculty"])
        log = task.get_logger()
        log.report_single_value("train_events", int(train["event_id"].nunique()))
        log.report_single_value("train_pairs", len(train))
        for i, loss in enumerate(getattr(model, "train_score_", [])):
            log.report_scalar("boosting", "train_score", value=float(loss), iteration=i)
    print(f"faculty ranker trained on {train['event_id'].nunique()} events / {len(train)} pairs")
    return model


def evaluate_faculty(roster, profiles, events, model, lakefs_commit: str):
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from clearml import Task
    from faculty_allocation import core
    from mlops_clearml.config import load_config

    fcfg = load_config()["faculty"]
    r = core.load_roster_frame(roster)
    pairs = core.build_training_pairs(r, profiles, events)
    _, test = core.time_split(pairs, fcfg["test_fraction"])
    res = core.evaluate(model, test)
    balance = core.workload_balance(test, core.scores(model, test), r)
    task = Task.current_task()
    if task is not None:
        task.set_parameters({"lakefs/commit_id": lakefs_commit})
        task.add_tags([f"lakefs:{lakefs_commit[:12]}", "faculty"])
        log = task.get_logger()
        for who in ("model", "least_loaded_baseline", "random_baseline"):
            for k in ("top1", "top3", "mrr"):
                log.report_scalar(f"holdout {k}", who, value=res[who][k], iteration=0)
        log.report_table("holdout", "by department", iteration=0, table_plot=res["by_department"].round(4))
        log.report_single_value("gini_top_picks", balance["gini_top_picks"])
        log.report_text(f"top-pick share by title: {balance['top_pick_share_by_title']} "
                        f"(roster: {balance['roster_share_by_title']})")
    print(f"faculty holdout: model {res['model']} | least-loaded {res['least_loaded_baseline']}")
    return {"metrics": {k: res["model"][k] for k in ("top1", "top3", "mrr")},
            "baselines": {k: res[k] for k in ("least_loaded_baseline", "random_baseline")}, "workload": balance}


def register_faculty(model, evaluation: dict, lakefs_commit: str, lakefs_repository: str, promotion_mode: str = ""):
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from clearml import Task
    from mlops_clearml import registry
    from mlops_clearml.config import load_config

    cfg = load_config()
    fcfg, project = cfg["faculty"], cfg["clearml"]["project"]
    mode = promotion_mode or cfg["promotion"].get("mode", "challenger")
    champion = registry.find_champion(project, fcfg["model_name"])
    task = Task.current_task()
    new = registry.register_model(
        task, model, model_name=fcfg["model_name"], metrics=evaluation["metrics"], lakefs_commit=lakefs_commit,
        lakefs_repository=lakefs_repository, params=fcfg["params"],
        tags=[registry.STAGING, f"lakefs:{lakefs_commit[:12]}"], project=project,
        comment=f"{fcfg['estimator']} ranking department faculty; lakeFS {lakefs_commit[:12]}")
    if champion is None:
        registry.promote(new, None, reason="first faculty-allocation model (bootstrap)")
        decision = "promoted"
    elif mode == "challenger":
        registry.mark_challenger(new, registry.challenger_models(project, fcfg["model_name"]))
        decision = "challenger"
    else:
        champ = registry.champion_metrics(champion) or {}
        better = evaluation["metrics"]["mrr"] >= champ.get("mrr", 0) * (1 + fcfg["min_relative_improvement"])
        if better:
            registry.promote(new, champion, reason="auto mode: MRR improved")
        decision = "promoted" if better else "kept-in-staging"
    registry.assign_project(new, project)  # again after tag edits: a tag update can reset the model's project
    if task is not None:
        task.set_parameters({"lakefs/commit_id": lakefs_commit, "registry/decision": decision, "registry/model_id": new.id})
        task.add_tags([f"lakefs:{lakefs_commit[:12]}", "faculty", decision])
    print(f"faculty: {decision} ({new.id})")
    return {"model_id": new.id, "decision": decision}


def compare_faculty(registration: dict):
    import os, sys  # noqa: E401
    root = os.environ.get("RVCE_PROJECT_ROOT")
    if root and root not in sys.path:
        sys.path.insert(0, root)
    from clearml import Task
    from faculty_allocation import compare

    if registration.get("decision") != "challenger":
        print(f"faculty: nothing to compare ({registration.get('decision')})")
        return {"skipped": True}
    s = compare.run(registration["model_id"], task=Task.current_task())
    print(f"faculty comparison: {'PASSED' if s['passed'] else 'FAILED'} "
          f"{[(g['gate'], g['passed']) for g in s['gates']]}")
    return {"passed": s["passed"], "gates": s["gates"]}
