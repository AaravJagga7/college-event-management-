"""
Lifecycle settings in ``config.yaml`` (``monitoring`` / ``governance`` sections).

``update_top_level_section`` rewrites a single top-level YAML block in place
so the rest of the hand-written, commented config file is preserved
(``yaml.safe_dump`` would drop every comment).
"""

from __future__ import annotations

import os
import re
from copy import deepcopy
from typing import Any, Dict

import yaml

CONFIG_PATH = os.getenv("MLOPS_CONFIG_PATH", "config.yaml")

DEFAULTS: Dict[str, Any] = {
    "monitoring": {
        "task": "approval",
        "min_labelled_rows": 30,
        "lookback_days": 7,
        "evidently_workspace": "evidently_workspace",
        "retraining": {
            "drift_share_threshold": 0.30,
            "accuracy_drop_threshold": 0.05,
            "new_rows_threshold": 500,
            "cooldown_hours": 24,
        },
    },
    "governance": {
        "owner": "rvce-mlops-team",
        "require_manual_approval": False,
        "fairness_column": "event_category",
        "fairness": {
            "min_disparate_impact": 0.80,       # four-fifths rule; FAIL blocks promotion
            "max_equal_opportunity_gap": 0.20,  # TPR gap; WARN only
        },
        "comparison": {
            "primary_metric": "roc_auc",
            "min_improvement": 0.01,
            "max_latency_regression_pct": 10.0,
            "max_size_regression_pct": 10.0,
        },
    },
}


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for k, v in (override or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_lifecycle_config(path: str = None) -> Dict[str, Any]:
    path = path or CONFIG_PATH
    raw: Dict[str, Any] = {}
    if os.path.isfile(path):
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    return {key: _merge(DEFAULTS[key], raw.get(key) or {}) for key in DEFAULTS}


def update_top_level_section(path: str, key: str, value: Dict[str, Any], header_comment: str = "") -> None:
    """Replace (or append) the top-level ``key:`` block of a YAML file, leaving other text untouched."""
    text = open(path).read() if os.path.isfile(path) else ""
    block = yaml.safe_dump({key: value}, sort_keys=False, default_flow_style=False).rstrip() + "\n"
    if header_comment:
        block = "".join(f"# {line}\n" if line else "#\n" for line in header_comment.splitlines()) + block

    lines = text.splitlines(keepends=True)
    key_line = next((i for i, ln in enumerate(lines) if re.match(rf"^{re.escape(key)}\s*:", ln)), None)
    if key_line is None:
        sep = "" if not text or text.endswith("\n\n") else ("\n" if text.endswith("\n") else "\n\n")
        new_text = text + sep + block
    else:
        # include contiguous comment lines directly above the key (our previous header)
        start = key_line
        while start > 0 and lines[start - 1].startswith("#"):
            start -= 1
        end = key_line + 1
        while end < len(lines) and not re.match(r"^[A-Za-z_][\w-]*\s*:", lines[end]):
            end += 1
        # keep blank lines / comments that belong to the next section
        while end > key_line + 1 and (lines[end - 1].strip() == "" or lines[end - 1].startswith("#")) and end < len(lines):
            end -= 1
        tail = lines[end:]
        new_text = "".join(lines[:start]) + block + ("\n" if tail and tail[0].strip() else "") + "".join(tail)
    with open(path, "w") as f:
        f.write(new_text)


def save_retraining_threshold(drift_share_threshold: float, provenance: Dict[str, Any], path: str = None) -> Dict[str, Any]:
    """Persist the experiment-derived drift threshold into ``monitoring.retraining``."""
    path = path or CONFIG_PATH
    raw = {}
    if os.path.isfile(path):
        with open(path) as f:
            raw = yaml.safe_load(f) or {}
    monitoring = _merge(DEFAULTS["monitoring"], raw.get("monitoring") or {})
    monitoring["retraining"]["drift_share_threshold"] = round(float(drift_share_threshold), 4)
    monitoring["retraining"]["drift_threshold_provenance"] = provenance
    update_top_level_section(
        path, "monitoring", monitoring,
        header_comment=("Production monitoring & retraining triggers.\n"
                        "drift_share_threshold is written by scripts/drift_degradation_experiment.py"),
    )
    return monitoring
