"""
Read datasets from lakeFS by branch / tag / commit.

Every pipeline run resolves the requested ref to an immutable commit id first,
so the data a model was trained on can always be re-read exactly.
"""

import io
import os
from typing import Any, Dict, Optional

import pandas as pd

DEFAULT_ENDPOINT = os.getenv("LAKEFS_ENDPOINT", "http://127.0.0.1:8020/api/v1")


def make_client(endpoint: Optional[str] = None, access_key: Optional[str] = None, secret_key: Optional[str] = None):
    from lakefs_sdk import Configuration
    from lakefs_sdk.client import LakeFSClient
    from lakefs_versioning import DEFAULT_ACCESS_KEY, DEFAULT_SECRET_KEY
    return LakeFSClient(Configuration(host=endpoint or DEFAULT_ENDPOINT,
                                      username=access_key or DEFAULT_ACCESS_KEY,
                                      password=secret_key or DEFAULT_SECRET_KEY))


def resolve_ref(client: Any, repository: str, ref: str) -> Dict[str, Any]:
    """Branch / tag / commit -> {'commit_id', 'message', 'creation_date', 'ref', 'ref_type'}."""
    commit = client.refs_api.log_commits(repository=repository, ref=ref, amount=1).results[0]
    ref_type = "commit" if commit.id.startswith(ref) else "branch_or_tag"
    return {"commit_id": commit.id, "message": commit.message, "creation_date": commit.creation_date,
            "ref": ref, "ref_type": ref_type, "metadata": dict(commit.metadata or {})}


def read_csv(client: Any, repository: str, commit_id: str, path: str) -> pd.DataFrame:
    """Read a CSV object at an exact commit."""
    raw = client.objects_api.get_object(repository=repository, ref=commit_id, path=path)
    return pd.read_csv(io.BytesIO(bytes(raw)))


def lakefs_uri(repository: str, ref: str, path: str) -> str:
    return f"lakefs://{repository}/{ref}/{path}"
