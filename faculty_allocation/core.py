"""
Faculty allocation: rank the faculty of an event's OWN department and pick a coordinator.

Data
  data/faculty/faculty_roster.csv                 REAL roster (department, name, email), provided by the user
  data/faculty/faculty_profiles_synthetic.csv     SYNTHETIC: years of experience, interest per event category,
                                                   monthly capacity (generated: scripts/faculty/generate_data.py)
  data/faculty/department_events_synthetic.csv    SYNTHETIC: historical department events + assigned coordinator

Hard rules (never learned, always enforced)
  * only faculty of the event's department are candidates
  * faculty already coordinating an overlapping event that day are excluded
  * faculty at their monthly capacity are excluded

Model: HistGradientBoostingClassifier on (event, candidate) pairs, P(candidate was assigned); candidates are ranked
by that probability. Features use only information known at allocation time (profile, title, history so far).
"""

import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

CATEGORIES = ["academic", "cultural", "fun_club", "sports", "technical"]
TYPE_LEVELS = {"Normal": 1, "Important": 2, "Very important": 3}
FEATURES = [
    "interest", "past_category_count", "past_total", "load_30d", "load_vs_dept_mean", "days_since_last",
    "capacity_left", "is_doctorate", "is_prof_title", "years_experience", "type_level", "duration_min",
    "expected_attendance", "dept_size", *[f"cat_{c}" for c in CATEGORIES],
]


# ------------------------------------------------------------------------------ roster
def title_of(name: str) -> str:
    n = name.strip()
    if re.match(r"^Dr\.?\s", n):
        return "Dr."
    if re.match(r"^Prof\.?\s", n):
        return "Prof."
    if re.match(r"^(Ms|Mrs|Mr)\.?\s", n):
        return "Ms./Mr."
    return "none"


def load_roster(path: str) -> pd.DataFrame:
    return load_roster_frame(pd.read_csv(path))


def load_roster_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise the roster columns (idempotent: accepts raw or already-normalised frames)."""
    if "faculty_id" in raw.columns:
        return raw
    df = raw.rename(columns={"S.No": "faculty_id", "Department / Programme": "department",
                                           "Faculty Name": "name", "Email Address": "email"})
    df["title"] = df["name"].map(title_of)
    return df


def time_minutes(t: str) -> int:
    dt = datetime.strptime(t.strip().replace(" ", "").upper(), "%I:%M%p")
    return dt.hour * 60 + dt.minute


# ------------------------------------------------------------------------------ allocation state (history so far)
class AllocationState:
    """Who coordinated what and when. Used for training (replaying history) and serving (live)."""

    def __init__(self, roster: pd.DataFrame, profiles: pd.DataFrame):
        self.roster = roster.set_index("faculty_id")
        self.profiles = profiles.set_index("faculty_id")
        self.by_dept = roster.groupby("department")["faculty_id"].apply(list).to_dict()
        self.assignments: Dict[int, List[Tuple[date, int, int, str]]] = defaultdict(list)  # fid -> (day, start, end, cat)

    def add(self, fid: int, day: date, start: int, end: int, category: str) -> None:
        self.assignments[int(fid)].append((day, start, end, category))

    def departments(self) -> List[str]:
        return sorted(self.by_dept)

    def busy(self, fid: int, day: date, start: int, end: int) -> bool:
        return any(d == day and s < end and start < e for d, s, e, _ in self.assignments[fid])

    def month_load(self, fid: int, day: date) -> int:
        return sum(1 for d, *_ in self.assignments[fid] if d.year == day.year and d.month == day.month)

    def load_30d(self, fid: int, day: date) -> int:
        lo = day - timedelta(days=30)
        return sum(1 for d, *_ in self.assignments[fid] if lo <= d < day)

    def candidates(self, department: str, day: date, start: int, end: int) -> Tuple[List[int], Dict[int, str]]:
        """Department faculty, minus hard-rule exclusions (returned with the reason)."""
        excluded, ok = {}, []
        for fid in self.by_dept.get(department, []):
            if self.busy(fid, day, start, end):
                excluded[fid] = "already coordinating an overlapping event"
            elif self.month_load(fid, day) >= int(self.profiles.loc[fid, "max_events_per_month"]):
                excluded[fid] = "monthly capacity reached"
            else:
                ok.append(fid)
        return ok, excluded

    def features(self, event: Dict[str, Any], fids: Iterable[int]) -> pd.DataFrame:
        day = event["day"]
        fids = list(fids)
        dept_loads = [self.load_30d(f, day) for f in self.by_dept[event["department"]]]
        mean_load = float(np.mean(dept_loads)) if dept_loads else 0.0
        rows = []
        for fid in fids:
            past = [a for a in self.assignments[fid] if a[0] < day]
            prof = self.profiles.loc[fid]
            title = self.roster.loc[fid, "title"]
            load = self.load_30d(fid, day)
            rows.append({
                "faculty_id": fid,
                "interest": float(prof[f"interest_{event['category']}"]),
                "past_category_count": sum(1 for a in past if a[3] == event["category"]),
                "past_total": len(past),
                "load_30d": load,
                "load_vs_dept_mean": load - mean_load,
                "days_since_last": min(365, (day - max(a[0] for a in past)).days) if past else 365,
                "capacity_left": int(prof["max_events_per_month"]) - self.month_load(fid, day),
                "is_doctorate": int(title == "Dr."),
                "is_prof_title": int(title == "Prof."),
                "years_experience": float(prof["years_experience"]),
                "type_level": TYPE_LEVELS[event["event_type"]],
                "duration_min": event["duration_min"],
                "expected_attendance": event["expected_attendance"],
                "dept_size": len(self.by_dept[event["department"]]),
                **{f"cat_{c}": int(event["category"] == c) for c in CATEGORIES},
            })
        return pd.DataFrame(rows)


def event_from_row(r: Dict[str, Any]) -> Dict[str, Any]:
    day = r["event_date"] if isinstance(r["event_date"], date) else datetime.strptime(str(r["event_date"]), "%Y-%m-%d").date()
    start = time_minutes(r["start_time"])
    return {"event_id": r.get("event_id"), "department": r["department"], "category": r["category"],
            "event_type": r["event_type"], "day": day, "start": start, "end": start + int(r["duration_min"]),
            "duration_min": int(r["duration_min"]), "expected_attendance": int(r["expected_attendance"])}


# ------------------------------------------------------------------------------ training data
def build_training_pairs(roster: pd.DataFrame, profiles: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Replay history chronologically: one row per (event, available candidate), label = was assigned."""
    state = AllocationState(roster, profiles)
    rows = []
    for r in events.sort_values(["event_date", "start_time_min", "event_id"]).to_dict("records"):
        ev = event_from_row(r)
        cands, _ = state.candidates(ev["department"], ev["day"], ev["start"], ev["end"])
        if r["assigned_faculty_id"] not in cands:  # history inconsistent with the hard rules: skip
            continue
        feats = state.features(ev, cands)
        feats["label"] = (feats["faculty_id"] == r["assigned_faculty_id"]).astype(int)
        feats["event_id"], feats["event_date"], feats["department"] = r["event_id"], ev["day"], ev["department"]
        rows.append(feats)
        state.add(r["assigned_faculty_id"], ev["day"], ev["start"], ev["end"], ev["category"])
    return pd.concat(rows, ignore_index=True)


def time_split(pairs: pd.DataFrame, test_fraction: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split by event: the newest events are the holdout (no leakage from the future)."""
    ev = pairs.drop_duplicates("event_id").sort_values(["event_date", "event_id"])["event_id"].tolist()
    cut = int(len(ev) * (1 - test_fraction))
    test_ids = set(ev[cut:])
    return pairs[~pairs["event_id"].isin(test_ids)], pairs[pairs["event_id"].isin(test_ids)]


# ------------------------------------------------------------------------------ model + ranking metrics
def build_model(params: Optional[Dict[str, Any]] = None):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(**(params or {"max_iter": 300, "learning_rate": 0.06, "max_leaf_nodes": 31,
                                                         "l2_regularization": 1.0, "random_state": 42}))


def train(pairs_train: pd.DataFrame, params: Optional[Dict[str, Any]] = None):
    model = build_model(params)
    model.fit(pairs_train[FEATURES], pairs_train["label"])
    return model


def scores(model, pairs: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(pairs[FEATURES])[:, 1]
    return np.asarray(model.score_pairs(pairs))


def per_event_ranks(pairs: pd.DataFrame, s: np.ndarray) -> pd.DataFrame:
    """Rank of the truly assigned faculty within each event (1 = model's top pick)."""
    df = pairs[["event_id", "department", "label"]].assign(score=s)
    df["rank"] = df.groupby("event_id")["score"].rank(ascending=False, method="first")
    truth = df[df["label"] == 1][["event_id", "department", "rank"]]
    n = df.groupby("event_id").size().rename("n_candidates")
    return truth.merge(n, on="event_id")


def ranking_metrics(ranks: pd.DataFrame) -> Dict[str, float]:
    r = ranks["rank"].to_numpy()
    return {"top1": float(np.mean(r == 1)), "top3": float(np.mean(r <= 3)), "mrr": float(np.mean(1.0 / r)),
            "events": int(len(r)), "mean_candidates": float(ranks["n_candidates"].mean())}


class LeastLoadedBaseline:
    """Rule-based baseline: pick the least-loaded candidate (ties: most experienced)."""
    def score_pairs(self, pairs: pd.DataFrame) -> np.ndarray:
        return -pairs["load_30d"].to_numpy() + 0.001 * pairs["years_experience"].to_numpy()


def evaluate(model, pairs_test: pd.DataFrame) -> Dict[str, Any]:
    ranks = per_event_ranks(pairs_test, scores(model, pairs_test))
    base = per_event_ranks(pairs_test, LeastLoadedBaseline().score_pairs(pairs_test))
    rnd = per_event_ranks(pairs_test, np.random.default_rng(0).random(len(pairs_test)))
    by_dept = ranks.groupby("department").apply(lambda g: pd.Series(ranking_metrics(g)), include_groups=False)
    return {"model": ranking_metrics(ranks), "least_loaded_baseline": ranking_metrics(base),
            "random_baseline": ranking_metrics(rnd), "by_department": by_dept.reset_index(), "ranks": ranks}


def workload_balance(pairs: pd.DataFrame, s: np.ndarray, roster: pd.DataFrame) -> Dict[str, Any]:
    """Fairness of who gets picked: share of top picks by title, and Gini of top picks across faculty."""
    df = pairs[["event_id", "faculty_id"]].assign(score=s)
    top = df.loc[df.groupby("event_id")["score"].idxmax(), "faculty_id"]
    counts = top.value_counts().reindex(roster["faculty_id"], fill_value=0).sort_values().to_numpy()
    n = len(counts)
    gini = float((2 * np.arange(1, n + 1) - n - 1).dot(counts) / (n * counts.sum())) if counts.sum() else 0.0
    by_title = roster.set_index("faculty_id").loc[top, "title"].value_counts(normalize=True).round(4).to_dict()
    roster_share = roster["title"].value_counts(normalize=True).round(4).to_dict()
    return {"gini_top_picks": gini, "top_pick_share_by_title": by_title, "roster_share_by_title": roster_share}
