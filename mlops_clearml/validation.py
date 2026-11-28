"""Raw booking data validation (schema, domains, integrity). Returns a report; ``passed`` gates the pipeline."""

from typing import Any, Dict, List

import pandas as pd

REQUIRED_COLUMNS = [
    "SNO", "Event", "Event_Category", "Faculty_id", "Faculty_Designation", "Registers", "Type",
    "Requested Room No", "Requested Venue", "Room_Capacity", "Request Date", "Request Submitted On",
    "Requested Time", "Duration", "Accept/Reject", "Budget",
]
DOMAINS = {
    "Event_Category": {"academic", "cultural", "fun_club", "sports", "technical"},
    "Type": {"Normal", "Important", "Very important"},
    "Faculty_Designation": {"Assistant Professor", "Associate Professor", "Professor"},
    "Accept/Reject": {"Accept", "Reject"},
}


def validate_raw(df: pd.DataFrame, min_rows: int = 500) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    def check(name: str, ok: bool, detail: str, value: float = 0.0) -> None:
        checks.append({"check": name, "passed": bool(ok), "detail": detail, "value": float(value)})

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    check("required_columns", not missing, f"missing: {missing}" if missing else "all present", len(missing))
    if missing:
        return {"passed": False, "checks": checks, "rows": int(len(df))}

    check("row_count", len(df) >= min_rows, f"{len(df)} rows (min {min_rows})", len(df))
    key_nulls = int(df[REQUIRED_COLUMNS].drop(columns=["Budget"]).isnull().sum().sum())
    check("no_nulls_in_key_fields", key_nulls == 0, f"{key_nulls} nulls", key_nulls)
    dup = int(df["SNO"].duplicated().sum())
    check("unique_sno", dup == 0, f"{dup} duplicate SNO", dup)
    for col, allowed in DOMAINS.items():
        bad = sorted(set(df[col].dropna().unique()) - allowed)
        check(f"domain_{col}", not bad, f"unexpected values: {bad}" if bad else "ok", len(bad))
    neg = int(((df["Registers"] < 0) | (df["Room_Capacity"] <= 0) | (df["Budget"] < 0)).sum())
    check("non_negative_numbers", neg == 0, f"{neg} rows with negative/zero values", neg)
    dates = pd.to_datetime(df["Request Date"], format="%m/%d/%Y", errors="coerce")
    submitted = pd.to_datetime(df["Request Submitted On"], format="%m/%d/%Y", errors="coerce")
    bad_dates = int(dates.isna().sum() + submitted.isna().sum())
    check("parseable_dates", bad_dates == 0, f"{bad_dates} unparseable dates", bad_dates)
    late = int((submitted > dates).sum())
    check("submitted_before_event", late == 0, f"{late} requests submitted after the event date", late)
    times = pd.to_datetime(df["Requested Time"], format="%I:%M%p", errors="coerce")
    check("parseable_times", times.notna().all(), f"{int(times.isna().sum())} unparseable times", times.isna().sum())
    return {"passed": all(c["passed"] for c in checks), "checks": checks, "rows": int(len(df)),
            "accept_rate": float((df["Accept/Reject"] == "Accept").mean())}
