#!/usr/bin/env python
"""
Generates the SYNTHETIC parts of the faculty-allocation dataset (the roster itself is real):

  data/faculty/faculty_profiles_synthetic.csv   years_experience, interest per category (0-1), max_events_per_month
  data/faculty/department_events_synthetic.csv  historical department events 2023-2025 with the coordinator
                                                that was assigned

Assignment history follows a hidden policy (interest in the category, seniority for important events,
recent workload, availability) plus noise, so the model has a realistic, learnable but imperfect signal.
Every row is labelled `synthetic=1`. Seeded and reproducible.

  python scripts/faculty/generate_data.py [--events 4000] [--seed 7]
"""

import argparse
import os
import sys
from datetime import date, timedelta

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from faculty_allocation.core import CATEGORIES, TYPE_LEVELS, AllocationState, load_roster  # noqa: E402

DATA = os.path.join(ROOT, "data", "faculty")
SLOTS = ["9:00am", "11:00am", "2:00pm", "4:00pm"]
DEPT_CATEGORY_MIX = {  # which kinds of events each department tends to run
    "Biotechnology": [0.45, 0.15, 0.1, 0.05, 0.25], "Chemical Engineering": [0.45, 0.15, 0.1, 0.05, 0.25],
    "Industrial Engineering & Management": [0.4, 0.2, 0.1, 0.05, 0.25], "Aerospace Engineering": [0.3, 0.1, 0.1, 0.05, 0.45],
}
DEFAULT_MIX = [0.25, 0.15, 0.1, 0.05, 0.45]
NAMES = {"academic": ["Guest Lecture", "Research Colloquium", "Workshop", "Seminar"],
         "cultural": ["Department Day", "Cultural Evening", "Freshers' Welcome"],
         "fun_club": ["Quiz Night", "Gaming League", "Treasure Hunt"],
         "sports": ["Inter-section Cricket", "Department Football Cup", "Sports Day"],
         "technical": ["Hackathon", "Tech Talk", "Project Expo", "Coding Contest"]}


def make_profiles(roster: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    exp_base = roster["title"].map({"Dr.": 14, "Prof.": 6, "Ms./Mr.": 4, "none": 8})
    prof = pd.DataFrame({"faculty_id": roster["faculty_id"],
                         "years_experience": np.clip(rng.normal(exp_base, 4), 1, 35).round(0)})
    interest = rng.dirichlet([1.2] * len(CATEGORIES), len(roster))
    for i, c in enumerate(CATEGORIES):
        prof[f"interest_{c}"] = (interest[:, i] / interest.max(axis=1)).round(3)
    prof["max_events_per_month"] = rng.choice([2, 3, 4], len(roster), p=[0.3, 0.5, 0.2])
    prof["synthetic"] = 1
    return prof


def make_events(roster: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    depts = roster["department"].value_counts()
    weights = (depts / depts.sum()).to_numpy()
    days = (date(2025, 12, 31) - date(2023, 1, 2)).days
    rows = []
    for i in range(n):
        dept = depts.index[rng.choice(len(depts), p=weights)]
        cat = CATEGORIES[rng.choice(len(CATEGORIES), p=DEPT_CATEGORY_MIX.get(dept, DEFAULT_MIX))]
        etype = rng.choice(list(TYPE_LEVELS), p=[0.5, 0.35, 0.15])
        rows.append({"event_id": f"E{i + 1:05d}", "department": dept,
                     "event_name": f"{rng.choice(NAMES[cat])} ({dept.split(' ')[0]})", "category": cat,
                     "event_type": etype, "event_date": (date(2023, 1, 2) + timedelta(days=int(rng.integers(0, days)))).isoformat(),
                     "start_time": rng.choice(SLOTS), "duration_min": int(rng.choice([60, 90, 120, 180])),
                     "expected_attendance": int(np.clip(rng.lognormal(4.3 + 0.3 * TYPE_LEVELS[etype], 0.5), 15, 1500))})
    return pd.DataFrame(rows)


def assign_history(roster, profiles, events, rng) -> pd.DataFrame:
    """Hidden policy: argmax over available department faculty of interest + seniority - workload + noise."""
    from faculty_allocation.core import event_from_row, time_minutes
    state = AllocationState(roster, profiles)
    prof = profiles.set_index("faculty_id")
    title = roster.set_index("faculty_id")["title"]
    events = events.assign(start_time_min=events["start_time"].map(time_minutes))
    events = events.sort_values(["event_date", "start_time_min", "event_id"]).reset_index(drop=True)
    assigned = []
    for r in events.to_dict("records"):
        ev = event_from_row(r)
        cands, _ = state.candidates(ev["department"], ev["day"], ev["start"], ev["end"])
        if not cands:
            assigned.append(None)
            continue
        lvl = TYPE_LEVELS[ev["event_type"]]
        score = np.array([
            2.2 * prof.loc[f, f"interest_{ev['category']}"]
            + (0.05 * min(prof.loc[f, "years_experience"], 25) if lvl >= 2 else 0.0)
            + (0.7 if lvl == 3 and title.loc[f] == "Dr." else 0.0)
            - 0.8 * state.load_30d(f, ev["day"])
            for f in cands]) + rng.gumbel(0, 0.45, len(cands))
        fid = cands[int(np.argmax(score))]
        state.add(fid, ev["day"], ev["start"], ev["end"], ev["category"])
        assigned.append(int(fid))
    events["assigned_faculty_id"] = assigned
    events = events.dropna(subset=["assigned_faculty_id"])
    events["assigned_faculty_id"] = events["assigned_faculty_id"].astype(int)
    events["synthetic"] = 1
    return events


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--events", type=int, default=4000)
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    roster = load_roster(os.path.join(DATA, "faculty_roster.csv"))
    profiles = make_profiles(roster, rng)
    events = assign_history(roster, profiles.drop(columns="synthetic"), make_events(roster, args.events, rng), rng)
    profiles.to_csv(os.path.join(DATA, "faculty_profiles_synthetic.csv"), index=False)
    events.to_csv(os.path.join(DATA, "department_events_synthetic.csv"), index=False)
    print(f"roster {len(roster)} faculty in {roster['department'].nunique()} departments (real)")
    print(f"profiles {len(profiles)} (synthetic), events {len(events)} with coordinators (synthetic), "
          f"{args.events - len(events)} dropped (no available faculty)")


if __name__ == "__main__":
    main()
