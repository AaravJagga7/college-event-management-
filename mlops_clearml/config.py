"""Pipeline configuration loader (configs/clearml/pipeline.yaml, overridable via CLEARML_PIPELINE_CONFIG)."""

import os
from typing import Any, Dict

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "configs", "clearml", "pipeline.yaml")


def load_config(path: str = None) -> Dict[str, Any]:
    with open(path or os.getenv("CLEARML_PIPELINE_CONFIG", DEFAULT_CONFIG)) as f:
        return yaml.safe_load(f)


def clean_subprocess_env(**extra) -> dict:
    """Environment for launching pipelines from inside a ClearML task: drop the parent's task/process ids,
    otherwise the child process attaches to the parent task instead of creating its own pipeline run."""
    import os
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("CLEARML_TASK", "CLEARML_PROC", "TRAINS_TASK", "TRAINS_PROC", "CLEARML_PARENT"))}
    env.update(extra)
    return env
