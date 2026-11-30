"""
Placeholder teachers for public demonstrations.

Same departments, titles and department sizes as the real roster, but invented names, example.com addresses and
newly shuffled ids, so a row cannot be matched to a person by name, e-mail, id or position.
"""

import os
import secrets
from functools import lru_cache

import pandas as pd

from faculty_allocation import core

DEMO_DOMAIN = "@example.com"
REAL_NAMES_MARKER = "REAL_NAMES"          # file beside a roster that carries real names (private previews only)


def anonymise(data_dir: str, out_dir: str, real_names: bool = False) -> int:
    """
    Write demo copies of the roster, profiles and department history into ``out_dir``. E-mails are always replaced.
    ``real_names`` keeps the teachers' names and marks the folder, so only a private preview will serve it.
    """
    roster = core.load_roster(os.path.join(data_dir, "faculty_roster.csv"))
    rng = secrets.SystemRandom()                         # unseeded on purpose: the mapping cannot be recreated
    new_ids = list(range(1, len(roster) + 1))
    rng.shuffle(new_ids)
    mapping = dict(zip(roster["faculty_id"], new_ids))
    demo = pd.DataFrame({"faculty_id": new_ids, "department": roster["department"].to_numpy(),
                         "title": roster["title"].to_numpy()}).sort_values(["department", "faculty_id"])
    codes = {d: "".join(w[0] for w in d.replace("&", " ").replace("-", " ").split() if w[0].isupper())
             for d in sorted(demo["department"].unique())}
    position = demo.groupby("department").cumcount() + 1
    demo["name"] = [f"{'' if t == 'none' else t + ' '}Teacher {codes[d]}-{n:02d}"
                    for t, d, n in zip(demo["title"], demo["department"], position)]
    demo["email"] = [f"teacher{i}{DEMO_DOMAIN}" for i in demo["faculty_id"]]
    os.makedirs(out_dir, exist_ok=True)
    marker = os.path.join(out_dir, REAL_NAMES_MARKER)
    if real_names:
        names = dict(zip(mapping.values(), roster["name"]))          # same person, new id
        demo["name"] = demo["faculty_id"].map(names)
        with open(marker, "w") as f:
            f.write("Real teacher names. Private preview only; never publish.\n")
    elif os.path.exists(marker):
        os.remove(marker)
    demo.rename(columns={"faculty_id": "S.No", "department": "Department / Programme", "name": "Faculty Name",
                         "email": "Email Address"})[["S.No", "Department / Programme", "Faculty Name", "Email Address"]
                                                    ].to_csv(os.path.join(out_dir, "faculty_roster.csv"), index=False)
    profiles = pd.read_csv(os.path.join(data_dir, "faculty_profiles_synthetic.csv"))
    profiles.assign(faculty_id=profiles["faculty_id"].map(mapping)).to_csv(
        os.path.join(out_dir, "faculty_profiles_synthetic.csv"), index=False)
    events = pd.read_csv(os.path.join(data_dir, "department_events_synthetic.csv"))
    events.assign(assigned_faculty_id=events["assigned_faculty_id"].map(mapping)).to_csv(
        os.path.join(out_dir, "department_events_synthetic.csv"), index=False)
    return len(demo)


@lru_cache(maxsize=4)
def _all_placeholder(path: str, mtime: float) -> bool:
    emails = pd.read_csv(path)["Email Address"].astype(str)
    return len(emails) > 0 and bool(emails.str.endswith(DEMO_DOMAIN).all())


def is_demo_data(data_dir: str) -> bool:
    """True only for placeholder teachers: no real names and no real addresses."""
    path = os.path.join(data_dir, "faculty_roster.csv")
    return (os.path.isfile(path) and not has_real_names(data_dir)
            and _all_placeholder(path, os.path.getmtime(path)))


def has_real_names(data_dir: str) -> bool:
    return os.path.isfile(os.path.join(data_dir, REAL_NAMES_MARKER))


def shareable(data_dir: str) -> bool:
    """
    May a deployment serve teacher previews? Placeholder teachers: yes. Real names: only on a Vercel *preview*,
    which sits behind the owner's Vercel login. A production (public) deployment never serves real names.
    """
    return is_demo_data(data_dir) or (has_real_names(data_dir) and os.getenv("VERCEL_ENV") == "preview")
