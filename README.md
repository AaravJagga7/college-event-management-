# 🏛️ RVCE 8th Mile Event Intelligence & MLOps Platform

[![CI](https://github.com/AaravJagga7/college-event-management-/actions/workflows/ci.yml/badge.svg)](https://github.com/AaravJagga7/college-event-management-/actions/workflows/ci.yml)
[![Vercel Deployment](https://github.com/AaravJagga7/college-event-management-/actions/workflows/vercel-deploy.yml/badge.svg)](https://github.com/AaravJagga7/college-event-management-/actions/workflows/vercel-deploy.yml)
[![Tests Passing](https://img.shields.io/badge/Tests-45%2F45%20Passing-brightgreen.svg)](tests/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com/)
[![Kubeflow Model Registry](https://img.shields.io/badge/Model%20Registry-Kubeflow%20v1alpha3-4285F4.svg)](app/registry.py)
[![DagsHub](https://img.shields.io/badge/DagsHub-Repo-181717.svg)](https://dagshub.com/AaravJagga7/college-event-management-)

An enterprise-grade, end-to-end reproducible MLOps platform engineered for automated event scheduling, venue collision prevention, student turnout prediction, and budget forecasting for **RV College of Engineering (RVCE)**'s flagship annual cultural and technical festival: **8th Mile (Ashtrang / Kannada Habba)**.

---

## 📌 Production Links & Live Endpoints

- **Production API URL**: [https://rvce-event-intelligence.vercel.app](https://rvce-event-intelligence.vercel.app)
- **Dagster UI & Asset Catalog**: [http://127.0.0.1:3001](http://127.0.0.1:3001) *(Software-Defined Assets, sensors & schedules via `./start_dagster.sh 3001`)*
- **lakeFS UI**: [http://127.0.0.1:8020](http://127.0.0.1:8020) *(data + model registry, `./start_lakefs.sh`)*
- **Interactive Executive UI**: [http://127.0.0.1:8000/ui](http://127.0.0.1:8000/ui) *(Live AI Simulator & Event Analytics)*
- **Jenkins CI/CD Dashboard**: [http://127.0.0.1:8000/jenkins](http://127.0.0.1:8000/jenkins) *(Interactive Build Stages & Console Output)*
- **TensorBoard Dashboard**: [http://localhost:6006](http://localhost:6006) *(Multi-Model Curves, HParams & Histograms)*
- **MLflow Tracking UI**: [http://127.0.0.1:5000](http://127.0.0.1:5000) *(128 Runs & Registered Models in `mlflow.db`)*
- **Swagger Interactive API Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **GitHub Repository**: [https://github.com/AaravJagga7/college-event-management-](https://github.com/AaravJagga7/college-event-management-)
- **DagsHub Remote**: [https://dagshub.com/AaravJagga7/college-event-management-](https://dagshub.com/AaravJagga7/college-event-management-)

---

## 🧠 Multi-Task Machine Learning Architecture

The platform solves three mission-critical operational challenges concurrently:

```
                          ┌───────────────────────────┐
                          │   Event Booking Proposal  │
                          └─────────────┬─────────────┘
                                        │
           ┌────────────────────────────┼────────────────────────────┐
           ▼                            ▼                            ▼
  [ Task A: Turnout ]          [ Task B: Approval ]         [ Task C: Budget ]
   Student Attendance           Booking Feasibility          Operational Cost
  ────────────────────         ────────────────────         ──────────────────
  Gradient Boosting / RF       Gradient Boosting / RF       Gradient Boosting / Ridge
  • R² Score:   0.846          • ROC-AUC:  0.879            • R² Score:  0.9991
  • Test MAE:   81.28          • F1-Score: 0.914            • Test MAE:  ₹3,686.96
  • Target: Registers          • Accuracy: 85.7%            • Test MAPE: 3.63%
```

### Task Specifications & Champion Performance

| Task | Objective | Target Variable | Champion Model | Production Performance | Production Gate |
|:---|:---|:---|:---|:---|:---|
| **Task A** | Expected Student Attendance | `TARGET_registers` | **Decision Tree / Gradient Boosting** | $R^2 = 0.846$, $\text{MAE} = 81.28$ | $R^2 \ge 0.50$, $\text{MAE} \le 95.0$ |
| **Task B** | Room Booking Feasibility | `TARGET_accept` | **Gradient Boosting / Random Forest** | $\text{ROC-AUC} = 0.879$, $F_1 = 0.914$, $\text{Acc} = 85.7\%$ | $\text{ROC-AUC} \ge 0.78$, $F_1 \ge 0.85$ |
| **Task C** | Recommended Budget Allocation | `TARGET_budget` | **Gradient Boosting Regressor** | $R^2 = 0.9991$, $\text{MAE} = ₹3,687$, $\text{MAPE} = 3.63\%$ | $R^2 \ge 0.95$, $\text{MAPE} \le 5.0\%$ |

---

## 🛠️ Full MLOps Architecture & Technology Stack

```
   Data Versioning               Pipelines & Models                Tracking & Registries              Serving & Web
 ┌─────────────────┐           ┌────────────────────┐            ┌───────────────────────┐          ┌────────────────┐
 │ lakeFS + DVC    │ ────────> │ Dagster            │ ─────────> │ Kubeflow Model Reg.   │ ───────> │ FastAPI        │
 │ 1,500 samples   │           │ Software-Def Assets│            │ (KFMR v1alpha3)       │          │ Uvicorn Worker │
 │ 21 Features     │           └────────────────────┘            ├───────────────────────┤          ├────────────────┤
 └─────────────────┘                     │                       │ MLflow (128 runs)     │          │ Analytics UI   │
                                         ▼                       ├───────────────────────┤          │ Jenkins CI UI  │
                               ┌────────────────────┐            │ TensorBoard (HParams) │          ├────────────────┤
                               │ Pytest Quality     │ ─────────> ├───────────────────────┤          │ Docker (3.12)  │
                               │ 45/45 Gate Tests   │            │ Weights & Biases      │          │ Vercel Server  │
                               └────────────────────┘            └───────────────────────┘          └────────────────┘
```

- **Inference & Serving**: FastAPI, Uvicorn (multi-worker async), Pydantic v2 schemas.
- **Model Registry**: **Kubeflow Model Registry (KFMR v1alpha3)** entity model with stage promotions (`Development` ➔ `Staging` ➔ `Production` ➔ `Archived`).
- **Pipeline Orchestration**: **Dagster** Software-Defined Assets (`dagster_orchestration/`), with asset checks, sensors and schedules.
- **Experiment Tracking**:
  - **TensorBoard**: Scalars (RMSE, MAE, Cross-Entropy, Accuracy, F1, AUC), HParams parallel coordinates, error distribution histograms, confusion matrices.
  - **MLflow**: 128 recorded runs, parameters, metrics, and registered models (`sqlite:///mlflow.db`).
  - **Weights & Biases (W&B) & DagsHub**: Artifact lineage, code commit bindings, dataset version tracking.
- **Data Versioning**: lakeFS (`lakefs://college-event-data/main/processed/features_ready.csv`) and DVC metadata.
- **Testing & Quality Assurance**: 45 Automated pytest validation tests (100% passing).
- **CI/CD & Containerization**: GitHub Actions (Ubuntu 26 / Node 22 / Python 3.12), Docker multi-stage builds (`python:3.12-slim`), Vercel deployment.

---

## 🧪 Comprehensive Pre-Deployment Validation & Drift Checks

All 45 tests across 5 test suites pass in ~4.4 seconds:

```
tests/test_api.py ................                                                [16 passed]
tests/test_model_performance.py ...                                              [ 3 passed]
tests/test_model_risk_quality.py ........                                        [ 8 passed]
tests/test_monitoring_and_drift.py ........                                      [ 8 passed]
tests/test_pre_deployment_validation.py ..........                               [10 passed]
=================================== 45 passed in 4.41s ====================================
```

### 1. Pre-Deployment Evaluation & Quality Gates
- **Accuracy & Error Metrics**: Verified Precision ($0.88$), Recall ($0.92$), F1-Score ($0.91$), Accuracy ($85.7\%$), ROC-AUC ($0.879$), Specificity, and Brier Probability Calibration Score ($\le 0.20$); Regression MSE, RMSE, MAE, MAPE ($3.63\%$), and $R^2$ ($0.9991$).
- **Holdout & 5-Fold Stratified Cross-Validation**: Validates generalization stability, preventing data leakage and ensuring the train-test generalization gap remains $< 5\%$.
- **Behavioral & Invariant Testing (CheckList Methodology)**:
  - Minimum Functionality Tests (MFT) for individual event genres.
  - Invariance Tests (INV) under non-causal input perturbations.
  - Directional Consistency / Monotonicity tests: higher room booking clashes strictly depress approval likelihood.
  - Slicing / Subgroup Accuracy across short vs. multi-hour and classroom vs. auditorium venues.
- **Fairness & Disparate Impact Audits**:
  - Four-Fifths (80%) Disparate Impact Rule verified across academic, cultural, fun club, sports, and technical event categories.
  - Equal Opportunity True Positive Rate (TPR) parity across faculty designation levels (Assistant vs Associate vs Professor).
- **Explainability & Attribution Consistency**: Validates global feature importances align with physical logic (room capacity, clash count, and duration are primary drivers).

### 2. Production Monitoring & Drift Detection
- **Population Stability Index (PSI)**: Evaluates input feature distributions (baseline vs monitored window); confirms $\text{PSI} < 0.25$ (stable).
- **Kolmogorov-Smirnov (KS) Test**: Two-sample nonparametric test confirming no statistically significant feature distribution shift.
- **Artificial Anomaly Sensitivity**: Verifies the drift alert triggers when anomalous shifts are introduced.
- **Wasserstein Distance & Jensen-Shannon (JS) Divergence**: Measures prediction probability distribution stability.
- **System Health & Latency SLA Verification**: Single-sample P50 ($<5\text{ms}$), P90 ($<10\text{ms}$), P95 ($<25\text{ms}$), and P99 ($<35\text{ms}$) latency SLA guarantees under load; batch throughput benchmark exceeding **12,000 queries/second (QPS)**.

---

## 🗂️ Repository Directory Layout

```
event-management/
├── app/
│   ├── main.py                  # FastAPI server with routing, telemetry & CORS
│   ├── config.py                # Environment configurations & SLA constants
│   ├── registry.py              # Kubeflow Model Registry (KFMR v1alpha3) implementation
│   ├── schemas.py               # Pydantic v2 schemas for requests & responses
│   ├── services.py              # Triple-task inference service & pre-warmed cache
│   ├── ui.py                    # Executive event analytics dashboard
│   └── jenkins_ui.py            # Real Jenkins 2.x interactive CI/CD dashboard
├── tests/
│   ├── conftest.py              # Pytest session fixtures & client mocks
│   ├── test_api.py              # 16 API endpoints & schema validation tests
│   ├── test_model_performance.py # 3 Performance gate checks (R2, MAE, AUC)
│   ├── test_model_risk_quality.py # 8 Monotonicity, capacity & fairness tests
│   ├── test_pre_deployment_validation.py # 10 Holdout, CV & metamorphic tests
│   └── test_monitoring_and_drift.py # 8 PSI, KS, latency SLA & QPS drift tests
├── reports/
│   ├── models/                  # Serialized .joblib champion model weights
│   ├── champion_metrics.json    # Champion model evaluation benchmarks
│   └── kubeflow_model_registry.json # Exported Kubeflow Model Registry store
├── .github/workflows/
│   ├── ci.yml                   # PR checks: lint, tests, coverage, quality gate, Trivy, image
│   └── vercel-deploy.yml        # Vercel Production deployment workflow
├── runs/college_event_tracking/ # TensorBoard event logs (scalars, hparams, histograms)
├── Dockerfile                   # Lean production Docker container (python:3.12-slim)
├── requirements.txt             # Full MLOps & Orchestration dependencies
├── requirements-api.txt         # Lightweight container inference dependencies
├── start_mlflow.py              # MLflow server launcher bound to sqlite:///mlflow.db
├── start_tensorboard.py         # TensorBoard server launcher (port 6006)
├── track_tensorboard.py         # TensorBoard experiment logger (HParams & Scalars)
├── train_models_kubeflow.py     # Model training & Kubeflow Registry export pipeline
└── rvce_8th_mile_data.csv       # 1,500-sample RVCE event booking dataset
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites & Environment Setup

```bash
# Clone the repository
git clone https://github.com/AaravJagga7/college-event-management-.git
cd college-event-management-

# Create virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the FastAPI Inference & UI Service

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
- **Executive UI**: [http://127.0.0.1:8000/ui](http://127.0.0.1:8000/ui)
- **Jenkins CI/CD UI**: [http://127.0.0.1:8000/jenkins](http://127.0.0.1:8000/jenkins)
- **Interactive Swagger Docs**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

### 3. Launch Observability & Tracking Services

```bash
# Start Dagster Webserver & Model Orchestrator (port 3000)
./start_dagster.sh 3000

# Execute full Dagster asset materialization with lakeFS in-process
python run_dagster_pipeline.py

# Start TensorBoard Experiment Tracking (port 6006)
python start_tensorboard.py 6006 runs/college_event_tracking

# Start MLflow Tracking Server (port 5000)
python start_mlflow.py 5000
```

### 4. Execute the Full Test Suite (117 tests)

```bash
pytest -v
```

---

## 🔄 Dagster Model Lifecycle (champion / challenger, governance, monitoring)

> **Data provenance:** `rvce_8th_mile_data.csv` is generated by `generate_rvce_data.py` (seeded) from the real
> 8th Mile venue and event catalogue. All infrastructure below runs for real (lakeFS server, Dagster, Aim,
> Evidently, FastAPI), but model metrics describe this synthetic dataset until real booking records are loaded.

```
approval_model ─► model_card ─► register_challenger ─[beats_champion, blocking]─► promote_model ─► audit_log
        └──────► risk_checklist (data quality · disparate impact · drift) ───────────────┘
approval/attendance_production_monitoring  (every 6h)  ─►  retraining_trigger_sensor  ─►  approval_retraining_job
```

| Piece | What it does |
|:---|:---|
| `mlops_lifecycle/registry.py` | lakeFS model registry: each version is a commit holding `model.pkl`, `metrics.json`, `model_card.md`, `data_commit.json`; roles are tags (`approval-champion`, `-previous-champion`, `-challenger`); promotions/rollbacks are commits with approver + reason metadata |
| `beats_champion` (blocking check) | same held-out set; ROC-AUC ≥ +0.01, latency and size regress ≤ 10%; Markdown table + Plotly chart as metadata |
| `risk_checklist` | data quality, disparate impact on `event_category` (min 0.80, configurable), equal opportunity, drift |
| `manual_approval_job` / `rollback_job` | human promotion / rollback; approver + reason stored in the lakeFS commit; serving hot-reloads via `SERVING_RELOAD_URL` |
| `*_production_monitoring` | Evidently DataDrift + ValueDrift (target/prediction) + Classification/Regression presets on logged predictions vs. lakeFS reference; delayed labels joined on `request_id`; HTML to lakeFS, snapshots to `evidently_workspace/` |
| `retraining_trigger_sensor` | drift_share > threshold **or** accuracy drop > 5% **or** 500 new rows; 24h cooldown; run_key dedupe; reason in run config + tags |
| `optuna_sweep_job` | Optuna TPE sweep on the training split; every trial is an Aim run; best params feed `approval_model` |
| `scripts/drift_degradation_experiment.py` | covariate / concept / noise+missing / unseen-category shifts; writes the drift share at a 5% accuracy drop to `config.yaml` |
| `scripts/replay_production_traffic.py` | replays the held-out bookings through the live API and posts their recorded outcomes to `/feedback` |

Run the whole stack:
```bash
./start_lakefs.sh                    # lakeFS server  http://127.0.0.1:8020  (data in .lakefs/server/)
./start_dagster.sh 3001              # Dagster webserver + daemon (persistent .dagster_home/)
uvicorn app.main:app --port 8050     # API + dashboard  http://127.0.0.1:8050/ui
python scripts/drift_degradation_experiment.py
python scripts/replay_production_traffic.py --api http://127.0.0.1:8050
aim up --repo .aim                   # Aim UI (training curves, Optuna trials, monitoring runs)
```

New API endpoints: `POST /reload` (hot-swap to the lakeFS champion), `POST /feedback` (delayed labels),
`POST /monitoring/flush-logs`, `GET /api/mlops/{champion,comparison,trends,retraining,lineage,governance,risk,registry-status}`,
`GET /api/dataset/summary`.

---

## 🧪 ClearML Training Pipeline (Step 1)

Independent of the Dagster stack (no Dagster / MLflow / DVC imports). The data is read from lakeFS at an
exact commit, and every task and model carries that commit.

```
load_data (lakeFS branch/tag/commit -> commit id) -> validate_data -> build_features
   -> train_{attendance, budget, room} -> evaluate_{...} -> register_{...}
```

| Path | Purpose |
|:---|:---|
| `infra/clearml-server/docker-compose.yml` | self-hosted ClearML server 2.4.0 (pinned images, 127.0.0.1-only ports) |
| `scripts/clearml/setup_server.sh` | starts Colima + server, generates API keys into `infra/clearml-server/.env`, writes `~/clearml.conf` |
| `scripts/clearml/start_agents.sh` | `clearml-agent` workers: `default` (steps) and `services` (controllers), in `.venv-clearml-agent` |
| `scripts/clearml/start_scheduler.sh` | TaskScheduler (weekly retrain + launch on new lakeFS commits) and TriggerScheduler (on `approved`) |
| `scripts/clearml/demo_step1.sh` | end-to-end demo |
| `configs/clearml/pipeline.yaml` | lakeFS ref, split, per-model estimator/params, promotion metric + minimum improvement |
| `mlops_clearml/` | `pipeline.py` (PipelineController), `steps.py`, `modeling.py`, `registry.py`, `approve.py`, `scheduler.py`, `lakefs_io.py`, `validation.py` |
| `feature_engineering.py` | the existing `extract_features` (moved unchanged out of the EDA script so it can be imported) |

**Model Registry tags:** `staging` (every candidate), `production` (exactly one champion per model),
`approved` (human sign-off via `approve.py`), `pending-approval` (when `promotion.require_approval: true`),
`previous-production` (rollback target), `lakefs:<commit12>` (full commit id in model metadata).
A candidate becomes `production` only if it beats the current champion **re-scored on the same held-out split**
(attendance/budget: MAE, room: ROC-AUC) by the configured minimum improvement.

"room" = the room-booking approval classifier (`TARGET_accept`); faculty allocation is not part of this pipeline.

```bash
./scripts/clearml/setup_server.sh          # ClearML UI http://localhost:8080
./start_lakefs.sh &                        # lakeFS     http://127.0.0.1:8020
./scripts/clearml/start_agents.sh start    # workers for queues default + services
python -m mlops_clearml.pipeline           # controller here, steps on clearml-agent
python -m mlops_clearml.pipeline --local   # everything as local subprocesses
python -m mlops_clearml.pipeline --ref <lakeFS branch|commit>
python -m mlops_clearml.approve list
./scripts/clearml/start_scheduler.sh start
./scripts/clearml/demo_step1.sh
```
`--remote` (controller on the `services` queue) needs the code committed and pushed: the agent clones the
repository for the controller task, and untracked files are not part of ClearML's stored diff.
The agent uses its own virtualenv because `clearml-agent`'s `virtualenv` dependency requires
`packaging>=26.3`, which conflicts with `mlflow-skinny` in the project venv; tasks still run on the project interpreter.

---

## 🚀 Inference Service, Monitoring, Drift & Bias Testing (ClearML stack)

| Piece | Run | Output |
|:---|:---|:---|
| FastAPI service `inference_service/` (`/predict/{attendance,budget,room}`, `/feedback`, `/reload`, `/model-info`, `/health`, `/ready`, `/metrics`; `X-API-Key`) | `scripts/monitoring/up.sh` (Docker) or `uvicorn inference_service.main:app --port 8060` | ClearML `production` models, local cache fallback; structlog JSON logs; SQLite store `reports/serving/predictions.sqlite` |
| Prometheus + Grafana (+ Loki/Promtail: `up.sh --logs`) | `scripts/monitoring/up.sh` | Grafana http://localhost:3005 (dashboard "RVCE Inference — Model Monitoring"), Prometheus http://localhost:9090 with alert rules |
| Traffic replay (bookings unseen by all three models + real outcomes) | `python scripts/serving/replay_traffic.py --api http://127.0.0.1:8060 --pace 1` | predictions + ground truth |
| Serving monitor (Evidently drift + performance vs lakeFS tag `reference-v1`) | `python -m mlops_clearml.serving_monitor` | `reports/serving/drift_status.json` -> drift gauges; ClearML task `serving-monitor` |
| Drift & degradation experiment (new semester, larger events, higher budgets, new building) | `python -m mlops_clearml.drift_experiment` | `reports/drift_degradation/` (plots, Evidently HTML, results.csv); ClearML task |
| Model testing & bias (Deepchecks suites + Fairlearn) | `python -m mlops_clearml.model_testing` | `reports/model_testing/` (Deepchecks HTML, summary.json); ClearML task `model-testing-and-bias` |

Requests carry raw booking fields; features are computed with the training code (`feature_engineering.extract_features`).
History counters (`faculty_event_count`, `room_usage_count`, `earlier_clash_count`) must come from the booking system:
computing them over a small batch shrinks them ~5x and was shown to fake drift and degradation.

---

## 🔁 Retraining, Champion vs Challenger & Approval (ClearML)

```
TaskScheduler (daily 03:00 UTC)            mlops_clearml/scheduler.py
  -> Evidently drift + rolling MAE           serving_monitor on the API's logged requests vs lakeFS tag reference-v1
  -> thresholds + min samples + cooldown     mlops_clearml/retrain_trigger.py (every decision = ClearML task)
  -> lakeFS branch retrain-<UTC time>
  -> ClearML pipeline, challenger mode       register_<model> tags `challenger` (never promotes)
  -> compare_<model>                         mlops_clearml/compare.py
  -> human `approved` tag                    approve.py or ClearML UI (TriggerScheduler on-approved)
  -> promote: production -> challenger, old champion `archived`, FastAPI /reload
```

| Trigger rule | Value (configs/clearml/pipeline.yaml `retraining`) |
|:---|:---|
| drift share > threshold | 0.1818, only with >= 200 logged requests |
| rolling MAE > ratio x champion held-out MAE | 1.2x, only with >= 100 labelled requests |
| new raw rows on lakeFS main since champion commit | >= 500 |
| cooldown | at most one retrain per 7 days |

| Comparison | How |
|:---|:---|
| Holdout | challenger's test split at lakeFS tag `holdout-<commit12>`, minus every booking the champion trained on |
| Metrics | MAE / RMSE / R² / MAPE (regressors), ROC-AUC / F1 / accuracy (room) for both models, side by side in ClearML |
| Statistics | paired bootstrap of the metric gain (95% CI must exclude 0) + paired t-test on absolute errors |
| Slices | event category, event type, faculty designation, venue size (the data has no department column) |
| Fairness | Fairlearn MetricFrame for both models |
| Latency / size | timeit p50/p95 single-row, batch rows/s, pickle size |
| Live | shadow deployment: the API scores the challenger on real requests in the background, returns only the champion |
| Report | Evidently model-comparison HTML + comparison.json / CSVs as ClearML artifacts |

**Promotion rule:** MAE at least 2% lower (ROC-AUC +0.005 for room) and statistically significant; no key slice
worse than tolerance (10% MAE / 0.03 accuracy); no fairness gap worse by > 0.05; p95 latency <= 1.25x champion
and <= 50 ms; then a human adds `approved`.

```bash
python -m mlops_clearml.retrain_trigger --dry-run          # decide + log, never launch
python -m mlops_clearml.retrain_trigger --force --reason "new semester data"
python -m mlops_clearml.compare --model budget             # rerun the comparison for the newest challenger
python -m mlops_clearml.approve list
python -m mlops_clearml.approve approve <model_id> --approver <name> --reason "<why>"
python -m mlops_clearml.approve rollback budget-regressor --approver <name> --reason "<why>"
./scripts/clearml/start_scheduler.sh start                 # daily trigger + on-approved promotion
```

---

## 👩‍🏫 Faculty Allocation Model (department coordinators)

Allocates a faculty coordinator for a department's event, **only from that department**, and queues a notification.

| Data | Source |
|:---|:---|
| `data/faculty/faculty_roster.csv` | **real** roster: 183 faculty, 13 departments/programmes, names + institutional emails |
| `data/faculty/faculty_profiles_synthetic.csv` | **synthetic**: years of experience, interest per event category, monthly capacity |
| `data/faculty/department_events_synthetic.csv` | **synthetic**: 4,000 department events 2023-2025 with the coordinator assigned |

Generated by `scripts/faculty/generate_data.py` (seeded), committed to lakeFS `raw/faculty/` by `scripts/faculty/push_to_lakefs.py`.

**Model:** `HistGradientBoostingClassifier` scoring (event, candidate) pairs, candidates ranked by probability
(a different algorithm from the booking models). Hard rules, never learned: same department only; no faculty already
coordinating an overlapping event; monthly capacity respected. Evaluated on the newest 20% of events (time split):
top-1, top-3, MRR against least-loaded and random baselines, per-department slices, workload Gini and the share of
picks by title (Dr./Prof./none).

**Everywhere else:** ClearML pipeline branch `load_faculty_data -> train_faculty -> evaluate_faculty -> register_faculty
-> compare_faculty` (same lakeFS ref, same challenger/approval/archived/rollback flow, model `faculty-allocation-ranker`);
retraining trigger counts new department events; FastAPI `POST /allocate/faculty`, `GET /allocate/departments`,
`GET /allocate/notifications`, `POST /allocate/notifications/dispatch`; Prometheus + Grafana allocation and notification
panels; tests in CI and Jenkins.

**Notifications:** every assignment queues an email in the outbox (SQLite `notifications`). Nothing is sent unless
`NOTIFY_SMTP_HOST` is configured for the API; set `NOTIFY_REDIRECT_TO` to route all mail to a test inbox while trialling.
`python scripts/faculty/send_notifications.py [--send]`.

---

## 🏛️ Event → Department Router & Conference Teams

A second, separate model routes any college event or conference to its organising department; teachers of that
department are then assigned to the event's roles.

* **Data:** `data/faculty/college_events_synthetic.csv`: 3,000 **synthetic** events (IEEE/ACM/Springer international
  conferences, national conferences, workshops, FDPs, symposia, hackathons, guest lectures, project expos) for all 13
  departments of the real roster, ~20% with topics borrowed from related departments (`scripts/faculty/generate_college_events.py`).
* **Model** `event-department-router`: TF-IDF (word + char n-grams) + LogisticRegression on title/description/format/sponsor.
  Held-out (newest 20%): accuracy 90.2%, macro-F1 0.900, top-2 98.5%. Below 0.60 confidence the API asks for the department.
* **Teams:** conference = General Chair (Dr., most experienced) + Program Chair (Dr.) + 2 Session Chairs + Coordinator;
  workshop/FDP/symposium = Coordinator + Co-coordinator; hackathon/expo = Coordinator + 2 Judges; guest lecture = Coordinator.
  Ranked by the faculty ranker, department-only, clash and capacity rules, one role per teacher. Each assignment queues a notification.
* **Everywhere:** lakeFS `raw/faculty/college_events_synthetic.csv`; ClearML pipeline branch
  `load_router_data -> train_router -> evaluate_router -> register_router -> compare_router`; same challenger/approval flow;
  `POST /assign/event`; Prometheus/Grafana routing + roles panels; tests in CI/Jenkins.

`./scripts/start_all.sh` starts the whole stack after a reboot. Poster: `docs/poster/rvce_mlops_poster.pdf`.

---

## 🚢 CI/CD and Release Pipeline

**PR checks for `main`** (`.github/workflows/ci.yml`): Lint (ruff) · Unit tests (pytest) · Code coverage (min 65%) ·
Quality gate, SonarQube-style (bandit security, radon complexity/maintainability, coverage) · Secrets + dependency scan
(Trivy, pinned by digest) · Docker image build + Trivy image scan. On merge to `main` the image is pushed to
`ghcr.io/<owner>/rvce-inference`.

**Release** (Dagster job `release_pipeline_job`): the same gates → build → scan → push to the local registry
(`localhost:5001`) → deploy to staging (secrets from Vault, read-only AppRole) → smoke tests → **manual approval** →
blue-green canary (10 → 50 → 100%) judged from Prometheus → post-release monitoring. Any failure after traffic moves
rolls back to the previous colour. `target: rehearsal` runs the same flow on a separate environment.

```bash
./scripts/monitoring/up.sh                      # Prometheus + Grafana (dashboard "RVCE Release")
python -m release_pipeline.cli registry-up
python -m release_pipeline.cli vault-up         # dev-mode Vault: re-run after it restarts
./start_dagster.sh 3001                          # Launchpad -> release_pipeline_job
python -m release_pipeline.cli pending
python -m release_pipeline.cli approve <release_id> --approver <you> --reason "<why>"
python -m release_pipeline.cli rollback production --reason "<why>"
```

Scan policy: every secret blocks; in what ships (image and `inference_service/requirements.txt`) every CRITICAL and
every fixable HIGH blocks. The development/training environment (`ci/lock/requirements.txt`, not shipped) is scanned
and reported but does not block; it currently has unresolved findings that need a newer Python.

---

## 📡 REST API Reference

### Health & Observability
- `GET /health`: Liveness probe reporting model cache status and memory usage.
- `GET /ready`: Readiness probe confirming all three champion models are warmed in memory.
- `GET /monitoring/stats`: Live telemetry: uptime, total requests, error rates, P50/P90/P95/P99 latency metrics.
- `GET /metrics`: Prometheus-compatible exposition metrics.

### Model Registry & Lifecycle
- `GET /registry/models`: Returns metadata, active stages, and artifact paths for all registered models.
- `GET /registry/kubeflow`: Returns the complete **Kubeflow Model Registry (KFMR v1alpha3)** JSON catalog.
- `POST /registry/promote`: Promotes a model through lifecycle stages (`Development` ➔ `Staging` ➔ `Production` ➔ `Archived`).

### Multi-Task Predictions
- `POST /predict/attendance`: Forecasts student turnout ($R^2=0.846$).
- `POST /predict/approval`: Evaluates venue booking acceptance probability and risk flags.
- `POST /predict/budget`: Forecasts operational expenditure in INR ($\text{MAPE}=3.63\%$).
- `POST /predict/all`: Single-call unified evaluation returning attendance, approval, budget, and safety recommendations.
- `POST /predict/batch`: High-performance batch processing endpoint supporting up to 500 proposals per request.

#### Example Single-Call Unified Request (`POST /predict/all`):

```bash
curl -X POST "http://127.0.0.1:8000/predict/all" \
  -H "Content-Type: application/json" \
  -d '{
    "event_name": "8th Mile Battle of the Bands",
    "request_date": "2026-11-20",
    "submitted_date": "2026-11-10",
    "requested_time": "15:00",
    "duration_min": 180,
    "room_no": 101,
    "room_capacity": 600,
    "category": "cultural",
    "event_type": "Important",
    "faculty_designation": "Professor",
    "faculty_event_count": 50,
    "room_usage_count": 80,
    "earlier_clash_count": 0
  }'
```

#### Example Response:

```json
{
  "event_name": "8th Mile Battle of the Bands",
  "approval_prediction": {
    "is_approved": true,
    "approval_probability": 0.942,
    "decision_threshold": 0.5,
    "status": "APPROVED",
    "risk_factors": []
  },
  "attendance_prediction": {
    "predicted_attendance": 512,
    "fill_ratio": 0.853,
    "capacity_status": "OPTIMAL_CAPACITY"
  },
  "budget_prediction": {
    "estimated_budget_inr": 482500.0,
    "currency": "INR",
    "confidence_interval_95": [468000.0, 497000.0]
  },
  "summary_recommendation": "Event approved for scheduling in Room 101 with optimal capacity utilization.",
  "latency_ms": 3.84
}
```

---

## 🐳 Docker Containerization

The container is built from `python:3.12-slim` using `requirements-api.txt` for minimal image size and fast cold-starts:

```bash
# Build the production Docker image
docker build -t rvce-event-intelligence-api:latest .

# Run the containerized service
docker run -d --name rvce-api -p 8000:8000 rvce-event-intelligence-api:latest

# Verify container health
curl http://localhost:8000/health
```

---

## 👥 Contributors & Academic Context

Developed for **RV College of Engineering (RVCE)**, Bengaluru — Dept. of Computer Science & Engineering.  
Author: **Aarav Jagga** ([@AaravJagga7](https://github.com/AaravJagga7))  
Project: **8th Mile Festival Intelligent Operations & MLOps Platform**
