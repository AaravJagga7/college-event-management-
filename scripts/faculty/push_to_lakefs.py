#!/usr/bin/env python
"""Upload the faculty roster (real) + synthetic profiles/events to lakeFS main and commit."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from lakefs_sdk import models as lk  # noqa: E402

from mlops_clearml import lakefs_io  # noqa: E402
from mlops_clearml.config import load_config  # noqa: E402


def main():
    cfg = load_config()
    repo, branch, f = cfg["lakefs"]["repository"], cfg["lakefs"]["ref"], cfg["faculty"]["lakefs"]
    client = lakefs_io.make_client()
    files = {f["roster_path"]: "data/faculty/faculty_roster.csv",
             f["profiles_path"]: "data/faculty/faculty_profiles_synthetic.csv",
             f["events_path"]: "data/faculty/department_events_synthetic.csv",
             f["college_events_path"]: "data/faculty/college_events_synthetic.csv"}
    for dest, src in files.items():
        with open(os.path.join(ROOT, src), "rb") as fh:
            client.objects_api.upload_object(repository=repo, branch=branch, path=dest, content=fh.read())
    try:
        c = client.commits_api.commit(repository=repo, branch=branch, commit_creation=lk.CommitCreation(
            message="Faculty roster (real) + synthetic profiles, department events and college events/conferences",
            metadata={"roster": "real (user provided)", "profiles": "synthetic", "events": "synthetic", "college_events": "synthetic (conferences, workshops, ...)",
                      "generator": "scripts/faculty/generate_data.py"}))
        print("committed", c.id)
    except Exception as exc:
        if "no changes" not in str(exc).lower():
            raise
        print("no changes (already committed)")


if __name__ == "__main__":
    main()
