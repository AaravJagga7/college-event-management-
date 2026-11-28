# Model Card — Venue Booking Approval Classifier (v4)

> Generated 2026-11-28 05:43 UTC by Dagster run `7b39daec-c4ed-4a41-a3aa-3ad899a6d9ac`. This file is committed to lakeFS next to `model.pkl`.

## 1. Model details

| Field | Value |
|---|---|
| Registry name | `approval` |
| Version | v4 |
| Algorithm | RandomForestClassifier (scikit-learn) |
| Task | binary classification (target `TARGET_accept`) |
| Features | 22 |
| Owner | rvce-mlops-team |
| Git commit | `21399ca7ead9741fb1ac26ac76d32b30ee4a6d02-dirty` |
| Aim run | `95d365eabc424af4a1354a44` |

**Hyperparameters**

- `class_weight`: None
- `max_depth`: 10
- `max_features`: sqrt
- `min_samples_leaf`: 8
- `n_estimators`: 150
- `random_state`: 42


## 2. Intended use

Decision support for RVCE campus venue booking: estimates the probability that an event booking request will be accepted so coordinators can resolve clashes and capacity issues early.

- **Primary users:** Event coordinators, faculty leads and the campus venue office.
- **In scope:** RVCE 8th Mile festival and campus event bookings with the 22 engineered features of the feature store.
- **Out of scope:** Fully automated rejection without human review; venues, institutions or event types not represented in the training data; any use for evaluating individual people.

## 3. Training data

| Field | Value |
|---|---|
| lakeFS data commit | `b696d0710fcc6e9edd5271618bc4f7b5e23886c9010bdf86e8000657ee644194` |
| Dataset URI | `lakefs://college-event-data/b696d0710fcc6e9edd5271618bc4f7b5e23886c9010bdf86e8000657ee644194/processed/features_ready.csv` |
| Rows (train / held-out) | 1200 / 300 |
| Positive rate (train) | 79.8% |
| Split | stratified 80/20, random_state=42 |

## 4. Overall metrics (held-out set)

| Metric | Value |
|---|---|
| accuracy | 0.8833 |
| f1 | 0.9293 |
| precision | 0.8984 |
| recall | 0.9623 |
| roc_auc | 0.8904 |


## 5. Per-segment metrics (event_category)

| Segment | n | Accuracy | F1 | ROC-AUC | Selection rate |
|---|---|---|---|---|---|
| academic | 41 | 0.902 | 0.944 | 0.987 | 0.927 |
| cultural | 128 | 0.828 | 0.879 | 0.848 | 0.734 |
| fun_club | 33 | 0.970 | 0.984 | 0.933 | 0.939 |
| sports | 28 | 0.821 | 0.898 | 0.670 | 0.929 |
| technical | 70 | 0.957 | 0.977 | 0.964 | 0.957 |


## 6. Fairness (event_category)

- **Disparate impact ratio** (min / max selection rate): **0.767** — disparate-impact rule FAILED (threshold 0.80)
- **Equal opportunity gap** (max − min TPR): **0.091**
- Lowest selection rate: `cultural`; highest: `technical`

## 7. Limitations

- Trained on a single institution's historical bookings; performance on other campuses is unknown.
- `fill_ratio` uses a forecast attendance at serving time, so attendance-model errors propagate into approval scores.
- Event categories are one-hot encoded; a category unseen at training time is treated as 'all zeros' (see drift experiment).
- Ground-truth labels arrive with a delay, so live accuracy is only measurable on the labelled subset of traffic.


## 8. Drift status

| Field | Value |
|---|---|
| Status | **DRIFT_DETECTED** |
| Drift share | 0.2 |
| Drifted columns | 5 |
| Source | reports/evidently_drift_report.json |

## 9. Retraining policy

Retraining is triggered automatically by the `retraining_trigger_sensor` when **any** of the following holds, subject to a 24h cooldown:

- Evidently drift share > **0.1818**
- Production accuracy drops more than **5.0%** relative to the champion
- **500** or more new rows arrive in the raw dataset

Every retrained model must pass the `beats_champion` gate (roc_auc ≥ +0.01, latency and size regress ≤ 10.0% / 10.0%) before promotion.

## 10. Owner & contact

rvce-mlops-team

## 11. Version history

| Version | Commit | Registered | Roles | roc_auc |
|---|---|---|---|---|
| v3 | `11a7394463e2` | 2026-11-19T19:52:55Z | challenger | 0.8904 |
| v2 | `4c589598d8dd` | 2026-11-19T18:01:25Z | — | 0.8904 |
| v1 | `f24deba5d7b0` | 2026-11-19T18:00:10Z | — | 0.8904 |

