"""Service settings (environment variables with the INFERENCE_ prefix)."""

from typing import List

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="INFERENCE_", env_file=".env.inference", extra="ignore")

    api_keys: List[str] = Field(default_factory=list, description="Accepted X-API-Key values (comma-separated env)")
    clearml_project: str = "RVCE Event Intelligence"
    model_names: dict = {"attendance": "attendance-regressor", "budget": "budget-regressor",
                         "room": "room-booking-classifier", "faculty": "faculty-allocation-ranker",
                         "router": "event-department-router"}
    router_min_confidence: float = 0.60
    faculty_data_dir: str = "data/faculty"
    production_tag: str = "production"
    shadow_tag: str = "challenger"   # empty string disables shadow deployment
    model_cache_dir: str = "model_cache"
    load_from_clearml: bool = True
    prediction_db: str = "reports/serving/predictions.sqlite"
    drift_status_file: str = "reports/serving/drift_status.json"
    rolling_mae_window: int = 200
    metrics_refresh_seconds: float = 30.0
    service_version: str = "1.0.0"


def get_settings() -> Settings:
    return Settings()
