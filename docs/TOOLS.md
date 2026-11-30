# How each tool works in this project

RVCE Event Intelligence predicts whether a venue booking will be approved, how many students will register and what budget is needed. It also suggests teachers for event duties and picks the organising department for an event.

Booking and event records are generated sample data. The teacher roster holds real people, so handle it with care.

## The big picture

```
data  ──►  lakeFS / DVC          versioned data
              │
              ▼
          Dagster / ClearML      validate, build features, train, compare
              │                  (Aim, TensorBoard, MLflow record the experiments)
              ▼
          model registry         a person approves before production
              │
              ▼
   release pipeline (Dagster)    lint, tests, scans, image, staging, canary, rollback
   GitHub Actions / Jenkins      (Docker, registry, Vault)
              │
              ▼
   dashboard + inference API     what people use
              │
              ▼
   Prometheus, Grafana, Loki,    watch traffic, errors and drift
   Evidently                     ──► retrain when needed
```

## Where everything is

| Tool | Job in this project | Address | Sign-in |
|---|---|---|---|
| Dashboard (FastAPI) | Booking, teacher duty, live drift | http://127.0.0.1:8050/ui | none |
| Dashboard in containers | Same, behind nginx | http://127.0.0.1:8040 | none |
| Inference API | Predictions for other programs | http://127.0.0.1:8060/docs | API key in `.env.inference` |
| Dagster | Pipelines, schedules, releases | http://127.0.0.1:3001 | none |
| lakeFS | Data and model versions | http://127.0.0.1:8020 | local example keys in `start_lakefs.sh` |
| ClearML | Training pipeline and model registry | http://localhost:8080 | type any name |
| MLflow | Model reports | http://127.0.0.1:5055 | none |
| Aim | Training curves and search trials | http://127.0.0.1:43800 | none |
| TensorBoard | Training charts | http://127.0.0.1:6006 | none |
| Evidently | Drift reports | http://127.0.0.1:8085 | none |
| Model drift page | Re-run checks, retrain buttons | http://127.0.0.1:8097 | none |
| Prometheus | Collects numbers from the services | http://127.0.0.1:9090 | none |
| Grafana | Charts of those numbers | http://localhost:3005 | `infra/monitoring/.env` |
| Loki | Stores logs (read them in Grafana) | port 3100 | through Grafana |
| Jenkins | CI server | http://127.0.0.1:8094 | `infra/jenkins/.env` |
| Local CI page | Lightweight CI runs | http://127.0.0.1:8091 | none |
| Vault | Deployment secrets | http://127.0.0.1:8200 | `infra/vault/.env` |
| Image registry | Stores built images | port 5001 | none |

All commands below run from the project folder.

---

## 1. Application

### Dashboard (FastAPI)
- **What it does:** the web app, in `app/`.
- **Tabs:** Overview, Book an Event, Teacher Duty, Models, Live, Drift, Deployments, MLOps.
- **Booking:** one request runs three models: attendance first, then approval and budget using that forecast.
- **Teacher duty:** ranks teachers of the event's own department, skipping clashes and anyone at their monthly limit. A person presses Allot. E-mail goes only after a button press and confirmation, and `.env.notify` currently redirects all of it to a test inbox.
- **Live:** measures drift on the last 300 bookings (needs 100). It can retrain, release blue-green (10% → 50% → 100%) and roll back. These releases never overwrite the served model files.
- **Start:**
  ```bash
  EVIDENTLY_LIVE_WORKSPACE=evidently_workspace DAGSTER_GRAPHQL_URL=http://127.0.0.1:3001/graphql \
    .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8050
  ```
- **Containers (port 8040):** `docker compose -f deployment/dashboard/docker-compose.yml up -d --build`. They cannot send e-mail or control deployments.

### Inference service
- **What it does:** a separate API in `inference_service/` with an API key, feedback, metrics and logs.
- **Models:** loads ClearML models tagged for production, with a local copy as fallback.
- **Records:** requests are stored in `reports/serving/predictions.sqlite` for drift and accuracy checks.
- **Start:** `./scripts/monitoring/up.sh`

---

## 2. Data

### lakeFS
- **What it does:** Git-like branches and commits for data and models.
- **How it is used:** pipelines read data at a chosen commit and record that commit with each model, so a model can be traced to its data.
- **Start:** `./start_lakefs.sh`

### DVC and DagsHub
- **DVC:** `dvc.yaml` describes the feature and training steps; `.dvc` files track data versions. Reproduce with `dvc repro`.
- **DagsHub:** the remote store for DVC. `scripts/dagshub/sync_registry.py` can copy ClearML results there. It needs a token and sends data outside this machine.

---

## 3. Pipelines and training

### Dagster
- **What it does:** runs the steps as *assets* (data, features, training, governance, registry, monitoring) in `dagster_orchestration/`.
- **Main jobs:**

| Job | Purpose |
|---|---|
| `rvce_event_intelligence_dagster_pipeline` | Whole flow from data to registry |
| `approval_retraining_job` | Retrain the approval model; must beat the champion |
| `production_monitoring_job` | Drift and performance check |
| `optuna_sweep_job` | Hyperparameter search |
| `manual_approval_job`, `rollback_job` | Human decisions on models |
| `release_pipeline_job` | Build and deploy the inference service |
| `approve_release_job`, `rollback_release_job` | Human decisions on releases |

- **Automation:** monitoring is scheduled every 6 hours. The daily schedule and both sensors are currently **off**.
- **Caution:** running the training assets overwrites served model files.
- **Start:** `./start_dagster.sh 3001`

### ClearML
- **What it does:** a second training pipeline with experiment tracking, a model registry and worker agents (`mlops_clearml/`).
- **Flow:** load from lakeFS → validate → features → train → evaluate → register → compare with the champion. A person approves promotion.
- **Projects:** `RVCE Event Intelligence` (pipeline and models) and `RVCE Model Reports` (report copies only; plots are on each run's **Plots** tab).
- **Start:**
  ```bash
  ./scripts/clearml/setup_server.sh
  ./scripts/clearml/start_agents.sh start
  .venv/bin/python -m mlops_clearml.pipeline
  .venv/bin/python -m mlops_clearml.approve list
  ```

### MLflow
- **What it does:** shows parameters, metrics, plots, theory notes and model files for each model, in the experiment `rvce-event-models`.
- **Not used for:** deciding what is served.
- **Start:** `.venv/bin/python start_mlflow.py 5055`, then log with `scripts/mlflow_tracking/log_models.py`.

### Aim, TensorBoard and Optuna
- **Aim:** records training curves, Optuna trials and monitoring runs from Dagster. Start: `./scripts/start_aim.sh`
- **TensorBoard:** charts written by `track_tensorboard.py` into `runs/`. Start: `.venv/bin/tensorboard --logdir runs --host 127.0.0.1 --port 6006`
- **Optuna:** tries many model settings and stops weak trials early (`optuna_sweep_job`).

### Model registries
There is more than one, so be clear which you mean:

| Registry | Used by |
|---|---|
| lakeFS registry | Dagster model lifecycle |
| ClearML models | ClearML pipeline and inference service |
| `reports/kubeflow_model_registry.json` | Dashboard. A local file in the Kubeflow format; no Kubeflow server runs |
| MLflow registry | Display only |

---

## 4. Quality, drift and fairness

### Evidently
- **What it does:** compares new data with reference data and reports drift and model quality.
- **Projects:** monitoring runs, drift between fest editions, teacher models, and `rvce-drift-live` for the dashboard's live window.
- **Start:** `./scripts/start_evidently.sh` (ports 8085 and 8097)
- **Note:** its drift score differs in size from the dashboard's, because the two calculate it differently.

### Deepchecks and Fairlearn
- **What they do:** test data and models, and measure whether approval rates differ between event categories.
- **Run:** `.venv/bin/python -m mlops_clearml.model_testing` (reports in `reports/model_testing/`)
- **Rule:** the lowest category approval rate must be at least 80% of the highest. See [GOVERNANCE.md](GOVERNANCE.md) for current results.

### Tests, lint and smoke tests

| Check | Tool | Command |
|---|---|---|
| Lint | ruff | `.venv/bin/python -m release_pipeline.cli lint` |
| Tests and coverage | pytest | `.venv/bin/python -m release_pipeline.cli test` |
| Security and complexity | bandit, radon | `.venv/bin/python -m release_pipeline.cli quality` |
| Secrets and vulnerabilities | Trivy | `.venv/bin/python -m release_pipeline.cli trivy-source` |
| Smoke | Python script | `.venv/bin/python deployment/smoke/smoke_test.py dashboard http://127.0.0.1:8050` |

- Lint and smoke also run from the browser: http://127.0.0.1:8050/docs#/Checks
- Both Docker builds stop if lint or the smoke test fails.
- Some model accuracy tests currently fail; see [GOVERNANCE.md](GOVERNANCE.md).

---

## 5. Build and release

### Docker, Colima and the image registry
- **Docker** packages the services; **Colima** runs Docker on this Mac (`colima start`).
- **Registry:** keeps built images. Start: `.venv/bin/python -m release_pipeline.cli registry-up`

### Release pipeline
- **Order:** lint and tests → quality gate and scan → build image → scan image → push → staging → smoke test → **approval** → blue-green canary → monitoring → rollback on failure.
- **Canary:** 10%, 50%, 100% of traffic, judged from Prometheus (errors and response time).
- **Practise safely:** use the `rehearsal` target. Settings are in `configs/release.yaml`.
- **Commands:**
  ```bash
  .venv/bin/python -m release_pipeline.cli pending
  .venv/bin/python -m release_pipeline.cli approve <release_id> --approver <name> --reason "<why>"
  .venv/bin/python -m release_pipeline.cli rollback rehearsal --reason "<why>"
  ```

### Vault
- **What it does:** gives the deploy step its keys, so they are not in code or images. The deploy login can only read.
- **Limit:** development mode; run setup again after a restart: `.venv/bin/python -m release_pipeline.cli vault-up`

### GitHub Actions, Jenkins and local CI
- **GitHub Actions** (`.github/workflows/ci.yml`): checks pushes and pull requests, then builds and publishes the image.
- **Jenkins** (`Jenkinsfile`): runs tests and builds the image on this Mac. Start: `./scripts/jenkins/up.sh`, then `./scripts/jenkins/agent.sh start`
- **Local CI** (`ci/`): runs real commands and shows results on port 8091. Start: `./ci/start.sh start`

### Vercel
- Hosts a limited online copy (`deployment/vercel/`).
- A workflow (`vercel-deploy.yml`) can deploy automatically on a push. Check what would be published first, especially the teacher roster.

---

## 6. Monitoring

### Prometheus
Reads `/metrics` from the dashboard, the inference service, release containers and the container exporter every 10 seconds.

| Measure | Metric | Alert when |
|---|---|---|
| CPU usage | `rvce_system_cpu_percent`, `rvce_container_cpu_percent` | computer above 90% for 5 minutes |
| Memory usage | `rvce_system_memory_percent`, `rvce_container_memory_bytes` | computer above 90% for 10 minutes |
| API latency | `rvce_http_request_duration_seconds`, `inference_request_latency_seconds` | slow predictions (p95) |
| Request count | `rvce_http_requests_total`, `inference_requests_total` | not alerted |
| Error rate | share of requests with a 5xx status | above 5% for 5 minutes |
| Container health | `rvce_container_up`, `rvce_container_healthy`, `rvce_container_restarts` | stopped, unhealthy or restarted |

Container figures come from `infra/monitoring/container_exporter.py`, which reads the Docker socket. It also raises alerts for drift and a missing model.

### Grafana

| Dashboard | Shows |
|---|---|
| RVCE Inference — Model Monitoring | Inference traffic, errors, model health |
| RVCE Live Metrics | Traffic, response time, computer load |
| RVCE Live Drift | The dashboard's live drift, model error, traffic split |
| RVCE Release | Release environments |
| RVCE System Health | CPU, memory, latency, requests, errors, container health |

Live Drift fills only while bookings reach the dashboard on port 8050.

### Loki and Promtail
Promtail collects container logs and Loki stores them. Search them in Grafana.

- **Start all monitoring:** `./scripts/monitoring/up.sh --logs`

---

## 7. Present in the code but not part of the main flow

| Item | State |
|---|---|
| Weights & Biases (`train_and_track_wandb.py`) | Runs offline without a key |
| Neptune (`train_models_neptune.py`) | Runs offline without a token |
| Kubernetes (`deployment/k8s-deployment.yaml`) | A description only; nothing is deployed to a cluster |

---

## Starting after a restart

1. `./scripts/start_all.sh` starts Colima, ClearML, lakeFS, the agents, monitoring with the inference service, Jenkins and local CI.
2. Start the rest separately, using the commands above: Dagster, dashboard, Evidently, Aim, TensorBoard, MLflow, Vault and the image registry.

## A short demonstration

1. **Dashboard:** check a booking, then suggest and allot a teacher.
2. **Live tab:** press **Start stream** and wait for drift to appear.
3. **Grafana** (RVCE Live Drift) and **Evidently** (`rvce-drift-live`): show the same change.
4. **Live tab:** retrain and release, then roll back.
5. **Dagster, ClearML, lakeFS:** show how a model is trained, compared and traced to its data.
