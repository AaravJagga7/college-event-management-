# Model Card: RVCE Event Intelligence

**Date:** 30 November 2026 · **Owner:** rvce-mlops-team · **Library:** scikit-learn 1.6.1
**Related:** [GOVERNANCE.md](GOVERNANCE.md), [project notebook](RVCE_Project_Explained.ipynb)

> **Status:** none of these models has an approved champion in the lakeFS registry. Booking and event history are synthetic. Use the outputs as suggestions for a person to check, not as decisions.

## Overview

| # | Model | Question | Algorithm | Status |
|---|---|---|---|---|
| 1 | Booking approval | Will the venue request be accepted? | Random Forest classifier | Served, not approved, **fails fairness** |
| 2 | Attendance forecast | How many will register? | Random Forest regressor | Served, **not reliable** |
| 3 | Budget estimate | What budget is needed? | Gradient Boosting regressor | Served, not approved |
| 4 | Teacher duty ranker | Which teacher of a department takes duty? | HistGradientBoosting | Demonstration |
| 5 | Event router | Which department organises an event? | TF-IDF + logistic regression | Demonstration |

## Intended use

- **Users:** event coordinators, faculty leads, the venue office.
- **Use for:** spotting likely clashes, estimating turnout and budget, shortlisting teachers.
- **Do not use for:** rejecting a request automatically, judging any person's performance, or events and venues unlike those in the data.

## Training data

| Item | Booking models | Teacher models |
|---|---|---|
| Source | `generate_rvce_data.py` (synthetic, fixed seed) | Synthetic events and profiles; real teacher roster |
| Size | 900 requests, 77,176 registrations | 4,000 department events, 3,000 college events, 183 teachers in 13 departments |
| Period | Fest editions 2024 to 2026 | 2023 to 2025 |
| Split | Random 80/20, seed 42 (720 / 180); approval is stratified | Oldest 80% to train, newest 20% to test |
| Personal data | None used as model input | Names and e-mails are not model inputs; the ranker uses title, workload, history and synthetic profile values |

Faculty names in the booking file are not model inputs; seniority level and a count of the faculty member's events are.

---

## 1. Booking approval

**File:** `reports/models/cls_random_forest.joblib` (SHA-256 starts `ed51388696224e7e`)
**Settings:** 150 trees, maximum depth 10, at least 8 samples per leaf, `max_features="sqrt"`
**Inputs:** 22 (calendar, time, duration, notice, priority, seniority, venue, usage counts, earlier room clashes, category, fill ratio)

| Metric (180 held-out requests) | Value |
|---|---|
| ROC-AUC | 0.898 |
| Accuracy | 0.856 |
| Precision / Recall | 0.878 / 0.942 |
| F1 | 0.909 |
| Brier score | 0.110 |
| Always answering "accept" | accuracy 0.767 |

| Actual \ Predicted | Reject | Accept |
|---|---|---|
| Reject | 24 | 18 |
| Accept | 8 | 130 |

**Most used inputs:** earlier room clashes (0.35), fill ratio (0.24), days of notice (0.07).

**As the app really serves it:** turnout is unknown at booking time, so a forecast fill ratio is used. Measured with the retrained attendance candidate: ROC-AUC **0.774**, accuracy **0.789**. The table above is therefore optimistic. The app currently uses the weaker served attendance model, so live results may be worse still.

### Fairness by event category

| Category | Requests | Accuracy | Share approved | True-positive rate |
|---|---|---|---|---|
| Academic | 23 | 0.91 | 0.83 | 1.00 |
| Cultural | 86 | 0.85 | 0.81 | 0.93 |
| Fun club | 10 | 1.00 | 0.80 | 1.00 |
| Sports | 24 | 0.83 | **0.67** | 0.88 |
| Technical | 37 | 0.81 | **0.95** | 0.97 |

- **Disparate impact 0.71, limit 0.80: FAIL.**
- True-positive-rate gap 0.125, limit 0.20: pass.
- In the data itself the ratio is 0.82, so the model widens the gap.
- Sports and fun club have few test requests, so these figures are uncertain.

**Limitations:** 18 of 42 real rejections are predicted as accepted. It can say "accept" for a double-booked room; the dashboard marks such cases "Needs review".

---

## 2. Attendance forecast

**File:** `reports/models/reg_random_forest.joblib` (SHA-256 starts `88dce55ee7b65a49`)
**Settings:** 150 trees, maximum depth 8, at least 3 samples per leaf · **Inputs:** 21

| Metric (180 held-out requests) | Served | Candidate (not served) |
|---|---|---|
| R² | **0.25** | 0.93 |
| Mean absolute error (students) | **87** | 24 |

Served model on the same rows: root mean squared error 118; typical (median) request has 22 registrations. Mean absolute error by category: academic 70, cultural 103, fun club 61, sports 93, technical 84.

**Why it is weak:** it was trained on the earlier dataset, whose turnout was far higher.
**Candidate:** Extra Trees, 300 trees, unlimited depth, at least 2 samples per leaf, chosen by 5-fold cross-validation.
**Recommendation:** replace the served model after approval.

---

## 3. Budget estimate

**File:** `reports/models/champion_budget_model.joblib` (SHA-256 starts `ce7b8aff3baacff6`)
**Settings:** 150 boosting stages, learning rate 0.05, depth 4 · **Inputs:** 22, including registrations

| Metric (180 held-out requests) | Served | Candidate (not served) |
|---|---|---|
| R² | 0.994 | 0.995 |
| Mean absolute error | ₹3,097 | ₹2,674 |
| Mean absolute percentage error | **5.6%** (limit 5%) | 4.8% |

Mean absolute error by category (served): academic ₹3,265, cultural ₹3,790, fun club ₹3,230, sports ₹2,506, technical ₹2,370.

**Most used inputs:** room capacity (0.47), room number (0.45), registrations (0.07).
**Limitations:** R² is near 1 because the synthetic budget follows a formula; real budgets would be far noisier. At booking time the model receives forecast registrations, which adds error not shown here. Rising costs cannot be seen in the inputs.

---

## 4. Teacher duty ranker

**File:** `reports/models/faculty_ranker.joblib`
**Task:** rank the teachers of the event's own department.

| Metric (newest 20% of events) | Model | Least-loaded rule | Random |
|---|---|---|---|
| Correct teacher ranked first | 0.35 | 0.14 | 0.06 |
| Correct teacher in top 3 | 0.66 | 0.36 | 0.20 |
| Mean reciprocal rank | 0.54 | 0.31 | 0.20 |

**Fixed rules, never learned:** own department only, no overlapping duty, monthly capacity.
**Limitations:** it learns synthetic assignment patterns, which include a preference for some titles and experience. Real use needs a workload-fairness review. A person confirms every assignment; the dashboard preview saves and sends nothing.

## 5. Event router

**File:** `reports/models/event_router.joblib`
**Task:** choose the organising department from the title, description, format and sponsor.

| Metric (newest 20% of events) | Value |
|---|---|
| Accuracy | 0.90 |
| Macro F1 | 0.90 |
| Correct department in top 2 | 0.985 |

Below 0.60 confidence the system asks for the department instead of choosing.
**Limitations:** synthetic titles are more regular than real ones.

---

## Drift

- Between fest editions, no booking input reaches the 0.10 stability watch level (calendar columns excluded).
- In simulations, larger turnout raises attendance error and cost inflation raises budget error; data drift does not detect cost inflation.
- Live monitoring so far rests on about 10 test requests, which is too few to judge.
- Details: dashboard **Drift** tab and the Evidently project `rvce-drift-analysis`.

## Traceability and open issues

- Served approval and budget files were retrained on the current data **without recorded approval**; attendance is unchanged from the earlier data.
- The training summary file can be rewritten by test or pipeline runs, so identify a served model by its checksum above.
- Full list of exceptions: [GOVERNANCE.md](GOVERNANCE.md), section 8.

## Reproduce

```bash
.venv/bin/python scripts/improve_models.py          # candidates and their scores
.venv/bin/python scripts/build_drift_analysis.py    # drift results
```
