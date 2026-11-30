"""
Plain-language theory notes attached to every MLflow run (artifact ``theory/theory.md``).

Each note explains the algorithm that run really used, the metrics it logged, how to read its plots, and what the
numbers of this run mean. Numbers are read from the run, never typed in.
"""
from typing import Dict

ALGORITHMS = {
    "RandomForestClassifier": ("Random Forest", """
A **decision tree** asks a chain of yes/no questions about the inputs. One deep tree memorises its training data.
A **random forest** trains many trees, each on a random sample of the rows (bootstrap sampling) and a random subset of
inputs at each split, then averages their votes. Averaging many different, imperfect trees lowers **variance**
(sensitivity to the particular training rows) without adding much **bias** (systematic error).

Key settings: `n_estimators` (number of trees), `max_depth` and `min_samples_leaf` (limit how detailed each tree may
become), `max_features` (inputs considered at each split)."""),
    "GradientBoostingClassifier": ("Gradient Boosting", """
**Boosting** builds small trees one after another. Each new tree is fitted to the errors left by the trees before it
(the negative gradient of the loss), and its contribution is scaled by the **learning rate**:

    F_m(x) = F_(m-1)(x) + learning_rate * h_m(x)

A small learning rate needs more trees but usually generalises better. It mainly reduces **bias**; too many deep trees
overfit."""),
    "ExtraTreesRegressor": ("Extremely Randomised Trees", """
Like a random forest, many trees are averaged. The difference: split **thresholds are chosen at random** and the best
of these random splits is kept, usually using all training rows. The extra randomness lowers variance further and
trains quickly. A regression prediction is the average of the trees' values."""),
    "HistGradientBoostingClassifier": ("Histogram Gradient Boosting", """
Gradient boosting that first groups each input into a limited number of bins (a histogram), so finding splits is fast
on large tables. Here it is used for **learning to rank**: each (event, teacher) pair gets the probability that this
teacher is assigned, and the department's teachers are sorted by that probability (a *pointwise* ranking method)."""),
    "TF-IDF + LogisticRegression": ("TF-IDF with logistic regression", """
**TF-IDF** turns text into numbers: a word or character group scores high when it is frequent in one title but rare in
others, `tf * log(N / df)`. **Logistic regression** learns one weight per term and department and turns the weighted
sum into probabilities (softmax). If the highest probability is below the confidence limit, the system asks for the
department instead of guessing."""),
}
ALGORITHMS["RandomForestRegressor"] = ("Random Forest (regression)", ALGORITHMS["RandomForestClassifier"][1]
                                       + "\nFor regression the prediction is the **average** of the trees' values.")
ALGORITHMS["GradientBoostingRegressor"] = ("Gradient Boosting (regression)", ALGORITHMS["GradientBoostingClassifier"][1]
                                           + "\nFor regression each tree corrects the remaining numeric error.")

METRICS = {
    "classification": """
| Metric | Meaning |
|---|---|
| Accuracy | share of all decisions that are right |
| Precision | of the requests predicted *accept*, how many really were |
| Recall | of the real *accepts*, how many were found |
| F1 | harmonic mean of precision and recall: `2PR / (P + R)` |
| ROC-AUC | chance that a random accepted request scores above a random rejected one; 0.5 is guessing, 1.0 perfect |
| Brier score | mean squared gap between predicted probability and outcome; lower is better |
| Baseline accuracy | accuracy of always answering *accept*; a useful model must clearly beat it |

**Plots.** *Confusion matrix:* rows are the truth, columns the prediction; the off-diagonal cells are the mistakes.
*ROC curve:* true-positive rate against false-positive rate over all thresholds. *Precision-recall:* the trade-off
between the two, informative when one class is much more common.""",
    "regression": """
| Metric | Meaning |
|---|---|
| MAE | average size of the error, in the target's own unit |
| RMSE | square root of the mean squared error; punishes large misses more |
| Median absolute error | the typical miss, not affected by outliers |
| MAPE | average error as a percentage; very large when actual values are small |
| R² | share of the variation explained: 1 is perfect, 0 is no better than predicting the average |

**Plots.** *Predicted vs actual:* points on the dashed line are perfect. *Errors:* a narrow histogram centred on zero
is good; a shifted one means the model is systematically high or low.""",
    "ranking": """
| Metric | Meaning |
|---|---|
| Top-1 | how often the truly assigned teacher is ranked first |
| Top-3 | how often they are among the first three |
| MRR | mean of `1 / rank`: rewards putting the right teacher near the top |

The model is compared with two simple rules (least loaded teacher, random choice). It is only useful if it beats them.""",
    "routing": """
| Metric | Meaning |
|---|---|
| Accuracy | share of events sent to the right department |
| Macro F1 | F1 computed per department, then averaged, so small departments count equally |
| Top-2 accuracy | right department is among the two most likely |
| Mean confidence | average probability of the chosen department |""",
}

COMMON = """
## How the score was measured
Part of the data is **held out**: the model never trains on it, and the metrics are computed only there. This estimates
behaviour on new requests. Teacher models are tested on the **newest** events, so the future never leaks into training.

## Permutation importance
One input is shuffled at a time and the drop in score is measured. A large drop means the model relies on that input.
It shows reliance, not cause and effect.

## Bias and variance
Too simple a model misses patterns (**underfitting**); too complex a model memorises noise (**overfitting**). The curve
metric shows the held-out score as trees are added: when it stops improving, more trees do not help.

## Limits
The booking and event data are **synthetic**. Results show that the method works, not how real events will behave.
"""

TASK = {"approval": ("Booking approval", "classification", "Will a venue request be accepted?"),
        "attendance": ("Attendance forecast", "regression", "How many students will register?"),
        "budget": ("Budget estimate", "regression", "How many rupees should be allocated?"),
        "teacher_duty": ("Teacher duty ranker", "ranking", "Which teacher of the department should take the duty?"),
        "event_router": ("Event router", "routing", "Which department organises this event?")}


def interpretation(task: str, m: Dict[str, float]) -> str:
    if task == "approval":
        gain = m["accuracy"] - m["baseline_accuracy"]
        return (f"Accuracy {m['accuracy']:.3f} against {m['baseline_accuracy']:.3f} for always accepting "
                f"({gain * 100:+.1f} points); ROC-AUC {m['roc_auc']:.3f}. This is measured with the real turnout; at "
                "booking time only a forecast is known, so live performance is lower. See the governance note on fairness.")
    if task in ("attendance", "budget"):
        unit = "students" if task == "attendance" else "rupees"
        verdict = "explains very little of the variation" if m["r2"] < 0.5 else "explains most of the variation"
        extra = " A near-perfect R² here reflects the formula used to create the synthetic budget." if task == "budget" else ""
        return f"Typical error is {m['mae']:,.0f} {unit} (MAE); R² {m['r2']:.3f}: the model {verdict}.{extra}"
    if task == "teacher_duty":
        return (f"The right teacher is first {m['top1']:.0%} of the time, against {m['baseline_top1']:.0%} for the "
                f"least-loaded rule and {m['random_top1']:.0%} for random choice.")
    return f"{m['accuracy']:.1%} of test events go to the right department; {m['top2_accuracy']:.1%} within the top two."


def note(task: str, algorithm: str, role: str, metrics: Dict[str, float]) -> str:
    title, kind, question = TASK[task]
    name, explanation = ALGORITHMS[algorithm]
    status = {"served": "This model is the one the app currently uses. It has no recorded approval.",
              "candidate": "This is a retrained candidate. It is **not** used by the app until a person approves it."}
    return (f"# {title}: theory\n\n**Question:** {question}\n**Type of problem:** {kind}\n\n"
            f"{status.get(role, 'Demonstration model.')}\n\n## The algorithm: {name}\n{explanation.strip()}\n\n"
            f"## The metrics\n{METRICS[kind].strip()}\n\n## What this run shows\n{interpretation(task, metrics)}\n"
            f"{COMMON}")


DRIFT = """# Drift, monitoring and governance: theory

## Two kinds of drift
- **Data drift:** the inputs change (for example, events become longer).
- **Model drift:** predictions get worse. This can happen with no visible input change, for example when costs rise.

## Population Stability Index (PSI)
The reference data is cut into bins; for each bin the share in the reference (e) and in the new data (a) is compared:

    PSI = sum over bins of (a - e) * ln(a / e)

| PSI | Reading |
|---|---|
| below 0.10 | stable |
| 0.10 to 0.25 | watch |
| above 0.25 | significant change |

Small samples give unreliable values, so drift on a handful of requests should not trigger action.

## Detecting model drift
It needs real outcomes. Error is tracked on recent labelled requests, and retraining is considered when it exceeds
1.2 times the starting error. Retrained models must still pass the comparison and fairness gates.

## Fairness gate
**Disparate impact** = lowest approval rate across event categories / highest. The limit is 0.80 (four-fifths rule).

## Release safety
**Blue-green:** the new version runs beside the old one. A **canary** moves traffic 10% → 50% → 100% while errors and
latency are watched; any failure returns traffic to the old version (**rollback**).

## Reading the charts in this run
Metrics ending in `_by_edition` use the fest year as the step. Metrics starting with `simulated_` use the severity of
a deliberately applied change, in percent, as the step. Simulated results are not observations.
"""
