"""
Real dashboard KPIs computed from the booking dataset (recomputed when the file changes).

Provenance is reported explicitly: rvce_8th_mile_data.csv is produced by
generate_rvce_data.py (seeded random generation grounded in the real 8th Mile
venues and event names), so the dashboard labels it as synthetic.
"""

import os
from functools import lru_cache
from typing import Any, Dict

import pandas as pd

RAW_PATH = os.getenv("RAW_DATA_PATH", "rvce_8th_mile_data.csv")
GENERATOR = "generate_rvce_data.py"


def _provenance() -> Dict[str, Any]:
    synthetic = os.path.isfile(GENERATOR)
    return {
        "file": RAW_PATH,
        "synthetic": synthetic,
        "note": (f"Generated sample data: made by {GENERATOR} (seeded) from the real 8th Mile venue & event catalogue"
                 if synthetic else "Recorded booking data"),
    }


@lru_cache(maxsize=4)
def _summary_for(path: str, mtime: float) -> Dict[str, Any]:
    df = pd.read_csv(path)
    df["request_date"] = pd.to_datetime(df["Request Date"], format="%m/%d/%Y", errors="coerce")
    accepted = df["Accept/Reject"].str.lower().eq("accept")
    fill = (df["Registers"] / df["Room_Capacity"]).clip(upper=5)
    by_day = df.groupby(df["request_date"].dt.date).size()
    peak_day = by_day.idxmax()
    peak_venue = df[df["request_date"].dt.date == peak_day]["Requested Venue"].mode().iat[0]
    monthly = df.groupby(df["request_date"].dt.to_period("M")).agg(bookings=("SNO", "size"), registrations=("Registers", "sum"))
    reasons = df.loc[~accepted, "Reject_Reason"].dropna().value_counts()

    def share(series: pd.Series) -> Dict[str, Any]:
        counts = series.value_counts()
        return {"labels": counts.index.tolist(), "counts": counts.astype(int).tolist(),
                "percent": (counts / counts.sum() * 100).round(1).tolist()}

    return {
        "rows": int(len(df)),
        "date_range": {"start": df["request_date"].min().date().isoformat(), "end": df["request_date"].max().date().isoformat()},
        "active_days": int(by_day.size),
        "kpis": {
            "bookings": int(len(df)),
            "unique_faculty": int(df["Faculty_id"].nunique()),
            "unique_events": int(df["Event"].nunique()),
            "registrations": int(df["Registers"].sum()),
            "avg_registrations": round(float(df["Registers"].mean()), 1),
            "accepted": int(accepted.sum()),
            "rejected": int((~accepted).sum()),
            "acceptance_rate": round(float(accepted.mean() * 100), 1),
            "top_reject_reason": reasons.index[0] if len(reasons) else None,
            "cancellation_requests": int(df["Request for Cancelling"].sum()),
            "rooms_unavailable": int(df["Room Available/Not Available"].str.lower().ne("available").sum()),
            "total_budget_inr": int(df["Budget"].sum()),
            "median_fill_ratio": round(float(fill.median()), 3),
            "overcapacity_events": int((fill > 1).sum()),
        },
        "peak": {"day": peak_day.isoformat(), "bookings": int(by_day.max()), "venue": peak_venue},
        "timeline": {"labels": [p.strftime("%b %Y") for p in monthly.index], "bookings": monthly["bookings"].astype(int).tolist(),
                     "registrations": monthly["registrations"].astype(int).tolist()},
        "categories": share(df["Event_Category"].str.replace("_", " ")),
        "designations": share(df["Faculty_Designation"]),
        "provenance": _provenance(),
    }


def get_dataset_summary(path: str = None) -> Dict[str, Any]:
    path = path or RAW_PATH
    return _summary_for(path, os.path.getmtime(path))
