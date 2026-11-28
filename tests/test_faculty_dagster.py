"""Teachers data in the Dagster graph: materializes the faculty assets and checks (mocked Aim)."""

from dagster import materialize

from dagster_orchestration.asset_checks import raw_data_integrity_check
from dagster_orchestration.assets import raw_event_data
from dagster_orchestration.definitions import defs
from dagster_orchestration.faculty_assets import faculty_assets, faculty_checks
from dagster_orchestration.resources import LakeFSResource


def test_teacher_assets_materialize_and_checks_pass():
    result = materialize([*faculty_assets, *faculty_checks, raw_event_data, raw_data_integrity_check],
                         resources={"lakefs": LakeFSResource(endpoint="http://127.0.0.1:9/api/v1")})
    assert result.success
    checks = {e.check_name: e.passed for e in result.get_asset_check_evaluations()}
    assert checks == {"faculty_roster_check": True, "department_only_history_check": True, "faculty_ranker_check": True,
                      "event_router_check": True, "raw_data_integrity_check": True}
    meta = next(e for e in result.get_asset_materialization_events() if e.asset_key.to_user_string() == "faculty_roster")
    text = str(meta.materialization.metadata)
    assert "@rvce.edu.in" not in text                     # no personal data in metadata
    assert meta.materialization.metadata["row_count"].value == 183


def test_teacher_assets_are_in_definitions():
    keys = {k.to_user_string() for k in defs.resolve_all_asset_keys()} if hasattr(defs, "resolve_all_asset_keys") else \
        {s.key.to_user_string() for s in defs.resolve_all_asset_specs()}
    assert {"faculty_roster", "faculty_ranker_model", "event_router_model", "college_events"} <= keys
