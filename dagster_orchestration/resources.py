"""
================================================================================
Dagster LakeFS Resource Definition
================================================================================
Provides a structured Dagster ConfigurableResource interface for lakeFS data
lake versioning, branching, and commit provenance tracking.
================================================================================
"""

import os
from typing import Dict, Any, Optional
from dagster import ConfigurableResource, ResourceDependency
from pydantic import Field
from lakefs_versioning import (
    LakeFSManager,
    DEFAULT_ENDPOINT,
    DEFAULT_ACCESS_KEY,
    DEFAULT_SECRET_KEY,
    DEFAULT_REPOSITORY,
    DEFAULT_BRANCH,
    DEFAULT_STORAGE_NAMESPACE
)


class LakeFSResource(ConfigurableResource):
    """
    Dagster resource that manages data lake versioning, metadata provenance,
    and Git-for-data lifecycle actions via lakeFS.
    """
    endpoint: str = Field(default=DEFAULT_ENDPOINT, description="lakeFS API endpoint")
    access_key: str = Field(default=DEFAULT_ACCESS_KEY, description="lakeFS Access Key ID")
    secret_key: str = Field(default=DEFAULT_SECRET_KEY, description="lakeFS Secret Access Key")
    repository: str = Field(default=DEFAULT_REPOSITORY, description="lakeFS repository name")
    branch: str = Field(default=DEFAULT_BRANCH, description="Target lakeFS branch")

    def get_manager(self) -> LakeFSManager:
        """Returns initialized LakeFSManager instance."""
        return LakeFSManager(
            endpoint=self.endpoint,
            access_key=self.access_key,
            secret_key=self.secret_key,
            repository=self.repository,
            branch=self.branch
        )

    def get_latest_commit(self) -> Dict[str, Any]:
        """Fetches the latest commit metadata from lakeFS."""
        manager = self.get_manager()
        return manager.get_latest_commit(self.branch)

    def commit_version(
        self,
        raw_path: str = "rvce_8th_mile_data.csv",
        processed_path: str = "features_ready.csv",
        message: Optional[str] = None
    ) -> Dict[str, Any]:
        """Creates a new versioned commit in lakeFS with cryptographic hash provenance."""
        manager = self.get_manager()
        return manager.sync_data(
            raw_path=raw_path,
            processed_path=processed_path,
            commit_msg=message
        )

    def get_lakefs_uri(self, object_path: str) -> str:
        """Constructs canonical lakefs:// URI for a given path."""
        clean_path = object_path.lstrip("/")
        return f"lakefs://{self.repository}/{self.branch}/{clean_path}"

    def register_model(
        self,
        model_name: str,
        local_path: str,
        stage: str = "Production",
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Registers a model in the lakeFS Model Registry with versioning & audit metadata."""
        manager = self.get_manager()
        return manager.register_model(
            model_name=model_name,
            local_path=local_path,
            stage=stage,
            metadata=metadata
        )


class ModelRegistryResource(ConfigurableResource):
    """
    Champion/challenger ModelRegistry on lakeFS. Reuses LakeFSResource's
    connection settings; falls back to the offline lakeFS store when no server
    is reachable (same behaviour as the existing ledger fallback).
    """
    lakefs: ResourceDependency[LakeFSResource]
    registry_branch: str = Field(default="model-registry", description="lakeFS branch holding model versions")
    monitoring_branch: str = Field(default="monitoring-reports", description="lakeFS branch for Evidently HTML reports")
    local_store_root: str = Field(default=os.getenv("LAKEFS_LOCAL_STORE", os.path.join(".lakefs", "store")),
                                  description="Offline lakeFS store location")

    def get_store(self):
        from mlops_lifecycle.lakefs_store import make_store
        return make_store(self.lakefs.get_manager(), local_root=self.local_store_root)

    def get_registry(self):
        from mlops_lifecycle.registry import ModelRegistry
        return ModelRegistry(self.get_store(), branch=self.registry_branch, source_branch=self.lakefs.branch)
