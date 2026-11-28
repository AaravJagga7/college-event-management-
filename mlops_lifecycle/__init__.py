"""
Model lifecycle layer for the RVCE 8th Mile MLOps platform.

Shared by Dagster assets, the FastAPI service, the drift experiment script and
the dashboard data-access layer:

  lakefs_store      lakeFS object/commit/tag store (live client or offline emulation)
  registry          champion/challenger ModelRegistry on lakeFS
  tracking          git SHA + Aim run helpers
  comparison        challenger-vs-champion gate (metric, latency, size)
  model_card        Jinja2 model card rendering, segment & fairness metrics
  governance        audit log + risk checklist
  monitoring        Evidently drift/performance monitoring with delayed labels
  triggers          retraining trigger decision logic (thresholds, cooldown, dedupe)
  prediction_logger Parquet request/prediction log written by the API
  lifecycle_config  monitoring/governance sections of config.yaml
  dashboard_data    data-access layer for the dashboard (Dagster GraphQL, Aim, lakeFS)
"""
