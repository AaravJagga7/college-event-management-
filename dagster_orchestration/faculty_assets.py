"""
Dagster assets for the teachers data and its two models:

  faculty_roster (real) ─┬─ faculty_profiles (synthetic) ─┐
                         ├─ department_events (synthetic) ┴─ faculty_ranker_model
                         └─ college_events (synthetic) ───── event_router_model

Teacher names and e-mail addresses are never put into asset metadata (only counts per department).
"""

import hashlib
import os

import joblib
import pandas as pd
from dagster import AssetCheckResult, AssetExecutionContext, MaterializeResult, MetadataValue, asset, asset_check

from dagster_orchestration.resources import LakeFSResource
from faculty_allocation import core, event_router
from mlops_clearml.config import load_config
from mlops_lifecycle.tracking import AimRunLogger, get_git_sha

DATA_DIR = os.path.join("data", "faculty")
RANKER_PATH = os.path.join("reports", "models", "faculty_ranker.joblib")
ROUTER_PATH = os.path.join("reports", "models", "event_router.joblib")


def _read(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(DATA_DIR, name))


def _data_asset(file_name: str, lakefs_key: str, lakefs: LakeFSResource, extra: dict) -> MaterializeResult:
    path = os.path.join(DATA_DIR, file_name)
    df = pd.read_csv(path)
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return MaterializeResult(metadata={
        "row_count": MetadataValue.int(len(df)), "sha256": MetadataValue.text(digest[:16]),
        "lakefs_uri": MetadataValue.text(lakefs.get_lakefs_uri(load_config()["faculty"]["lakefs"][lakefs_key])),
        **extra,
    })


@asset(group_name="data_ingestion", description="REAL teacher roster: 183 faculty across 13 departments.")
def faculty_roster(context: AssetExecutionContext, lakefs: LakeFSResource) -> MaterializeResult:
    roster = core.load_roster(os.path.join(DATA_DIR, "faculty_roster.csv"))
    return _data_asset("faculty_roster.csv", "roster_path", lakefs, {
        "provenance": MetadataValue.text("real (provided by the project owner)"),
        "departments": MetadataValue.int(roster["department"].nunique()),
        "faculty_per_department": MetadataValue.json(roster["department"].value_counts().to_dict()),
    })


@asset(deps=[faculty_roster], group_name="data_ingestion", description="SYNTHETIC teacher profiles (experience, interests, capacity).")
def faculty_profiles(context: AssetExecutionContext, lakefs: LakeFSResource) -> MaterializeResult:
    return _data_asset("faculty_profiles_synthetic.csv", "profiles_path", lakefs, {"provenance": MetadataValue.text("synthetic")})


@asset(deps=[faculty_roster], group_name="data_ingestion", description="SYNTHETIC department events with the assigned coordinator.")
def department_events(context: AssetExecutionContext, lakefs: LakeFSResource) -> MaterializeResult:
    return _data_asset("department_events_synthetic.csv", "events_path", lakefs, {"provenance": MetadataValue.text("synthetic")})


@asset(deps=[faculty_roster], group_name="data_ingestion", description="SYNTHETIC college events and conferences per department.")
def college_events(context: AssetExecutionContext, lakefs: LakeFSResource) -> MaterializeResult:
    events = _read("college_events_synthetic.csv")
    return _data_asset("college_events_synthetic.csv", "college_events_path", lakefs, {
        "provenance": MetadataValue.text("synthetic"),
        "events_per_format": MetadataValue.json(events["format"].value_counts().to_dict())})


@asset(deps=[faculty_roster, faculty_profiles, department_events], group_name="model_training",
       description="Ranks a department's teachers to coordinate an event (HistGradientBoosting).")
def faculty_ranker_model(context: AssetExecutionContext) -> MaterializeResult:
    cfg = load_config()["faculty"]
    roster = core.load_roster(os.path.join(DATA_DIR, "faculty_roster.csv"))
    pairs = core.build_training_pairs(roster, _read("faculty_profiles_synthetic.csv"), _read("department_events_synthetic.csv"))
    train, test = core.time_split(pairs, cfg["test_fraction"])
    model = core.train(train, cfg["params"])
    result = core.evaluate(model, test)
    os.makedirs(os.path.dirname(RANKER_PATH), exist_ok=True)
    joblib.dump(model, RANKER_PATH)
    with AimRunLogger(name="faculty_ranker", experiment="faculty_allocation", logger=context.log) as run:
        run.log_params({**cfg["params"], "git_sha": get_git_sha(short=True), "dagster_run_id": context.run_id})
        run.track_metrics({k: result["model"][k] for k in ("top1", "top3", "mrr")})
        aim_hash = run.hash
    return MaterializeResult(metadata={
        **{k: MetadataValue.float(round(result["model"][k], 4)) for k in ("top1", "top3", "mrr")},
        "least_loaded_top1": MetadataValue.float(round(result["least_loaded_baseline"]["top1"], 4)),
        "holdout_events": MetadataValue.int(result["model"]["events"]), "git_sha": MetadataValue.text(get_git_sha()),
        "aim_run_hash": MetadataValue.text(aim_hash), "artifact_path": MetadataValue.path(RANKER_PATH)})


@asset(deps=[college_events], group_name="model_training",
       description="Routes an event or conference to its department (TF-IDF + logistic regression).")
def event_router_model(context: AssetExecutionContext) -> MaterializeResult:
    cfg = load_config()["event_router"]
    train, test = event_router.time_split(_read("college_events_synthetic.csv"), cfg["test_fraction"])
    model = event_router.train(train, cfg["params"])
    result = event_router.evaluate(model, test)
    os.makedirs(os.path.dirname(ROUTER_PATH), exist_ok=True)
    joblib.dump(model, ROUTER_PATH)
    with AimRunLogger(name="event_router", experiment="faculty_allocation", logger=context.log) as run:
        run.log_params({**cfg["params"], "git_sha": get_git_sha(short=True), "dagster_run_id": context.run_id})
        run.track_metrics({k: result[k] for k in ("accuracy", "macro_f1", "top2_accuracy")})
        aim_hash = run.hash
    return MaterializeResult(metadata={
        **{k: MetadataValue.float(round(result[k], 4)) for k in ("accuracy", "macro_f1", "top2_accuracy")},
        "holdout_events": MetadataValue.int(result["events"]), "git_sha": MetadataValue.text(get_git_sha()),
        "aim_run_hash": MetadataValue.text(aim_hash), "artifact_path": MetadataValue.path(ROUTER_PATH)})


@asset_check(asset=faculty_roster, description="Unique ids and e-mails, no blanks, every teacher has a department.")
def faculty_roster_check() -> AssetCheckResult:
    roster = core.load_roster(os.path.join(DATA_DIR, "faculty_roster.csv"))
    problems = {"duplicate_ids": int(roster["faculty_id"].duplicated().sum()),
                "duplicate_emails": int(roster["email"].str.lower().duplicated().sum()),
                "blank_fields": int(roster[["name", "email", "department"]].isnull().sum().sum()),
                "bad_emails": int((~roster["email"].str.match(r"^[^@\s]+@rvce\.edu\.in$")).sum())}
    return AssetCheckResult(passed=not any(problems.values()),
                            metadata={k: MetadataValue.int(v) for k, v in problems.items()})


@asset_check(asset=department_events, description="Every historical coordinator belongs to the event's own department.")
def department_only_history_check() -> AssetCheckResult:
    roster = core.load_roster(os.path.join(DATA_DIR, "faculty_roster.csv")).set_index("faculty_id")["department"]
    events = _read("department_events_synthetic.csv")
    wrong = int((events["assigned_faculty_id"].map(roster) != events["department"]).sum())
    return AssetCheckResult(passed=wrong == 0, metadata={"cross_department_assignments": MetadataValue.int(wrong)})


@asset_check(asset=faculty_ranker_model, description="Ranker beats the least-loaded rule on the newest events.")
def faculty_ranker_check() -> AssetCheckResult:
    cfg = load_config()["faculty"]
    roster = core.load_roster(os.path.join(DATA_DIR, "faculty_roster.csv"))
    pairs = core.build_training_pairs(roster, _read("faculty_profiles_synthetic.csv"), _read("department_events_synthetic.csv"))
    result = core.evaluate(joblib.load(RANKER_PATH), core.time_split(pairs, cfg["test_fraction"])[1])
    model, base = result["model"]["mrr"], result["least_loaded_baseline"]["mrr"]
    return AssetCheckResult(passed=model > base, metadata={"mrr": MetadataValue.float(round(model, 4)),
                                                           "least_loaded_mrr": MetadataValue.float(round(base, 4))})


@asset_check(asset=event_router_model, description="Router accuracy at least 0.80 on the newest events.")
def event_router_check() -> AssetCheckResult:
    cfg = load_config()["event_router"]
    test = event_router.time_split(_read("college_events_synthetic.csv"), cfg["test_fraction"])[1]
    accuracy = event_router.evaluate(joblib.load(ROUTER_PATH), test)["accuracy"]
    return AssetCheckResult(passed=accuracy >= 0.80, metadata={"accuracy": MetadataValue.float(round(accuracy, 4))})


faculty_assets = [faculty_roster, faculty_profiles, department_events, college_events, faculty_ranker_model, event_router_model]
faculty_checks = [faculty_roster_check, department_only_history_check, faculty_ranker_check, event_router_check]
