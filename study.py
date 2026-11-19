"""Compare budgeted review models on the ULB/Worldline fraud benchmark."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

from study_support import REPORT, figure, report, save, snapshot, timed_load


SOURCE = "Source: ULB/Worldline, OpenML 1597. Transactions from two days in September 2013."
RAW_FEATURES = [f"V{k}" for k in range(1, 29)]
FEATURES = [*RAW_FEATURES, "log_amount"]
BUDGET = .003


def load():
    with snapshot("credit.arff").open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip().casefold() == "@data":
                break
        else:
            raise ValueError("No ARFF data section.")
        data = pd.read_csv(handle, header=None, names=["Time", *RAW_FEATURES, "Amount", "Class"])
    data["Class"] = data.Class.astype(str).str.strip("\"'").astype(int)
    if len(data) != 284_807 or data.Class.sum() != 492 or not data.Amount.ge(0).all():
        raise ValueError("The benchmark checksum passed but transaction support changed.")
    data = data.drop_duplicates().sort_values("Time", kind="stable").reset_index(drop=True)
    data["log_amount"] = np.log1p(data.Amount)
    return data


def time_split(data):
    first, second = data.Time.quantile([.60, .80])
    return data[data.Time.lt(first)], data[data.Time.ge(first) & data.Time.lt(second)], data[data.Time.ge(second)]


def points(rows, score):
    order = np.argsort(-score, kind="stable")
    chosen = rows.iloc[order[:max(1, int(round(len(rows) * BUDGET)))]]
    return {"budgeted_alerts": len(chosen), "positives_detected": int(chosen.Class.sum()),
            "budgeted_precision": float(chosen.Class.mean()), "budgeted_recall": float(chosen.Class.sum() / rows.Class.sum())}


def benchmark(data):
    train, validation, test = time_split(data)
    models = {
        "Weighted logistic": make_pipeline(RobustScaler(), LogisticRegression(
            max_iter=500, class_weight="balanced", random_state=16)),
        "Histogram boosting": HistGradientBoostingClassifier(max_iter=110, max_leaf_nodes=13, l2_regularization=9,
                                                              random_state=16),
        "Isolation forest": IsolationForest(n_estimators=100, max_samples=512, n_jobs=1, random_state=16),
    }
    val_score, tests, metrics = {}, {}, {}
    for name, model in models.items():
        if name == "Isolation forest":
            normal_reference = train.sample(n=min(55_000, len(train)), random_state=16)
            model.fit(normal_reference[FEATURES])
            score = lambda rows: -model.score_samples(rows[FEATURES])
        else:
            model.fit(train[FEATURES], train.Class)
            score = lambda rows: model.predict_proba(rows[FEATURES])[:, 1]
        val_score[name] = score(validation)
        scored = tests[name] = score(test)
        metrics[name] = {"ap": float(average_precision_score(test.Class, scored)), **points(test, scored)}
    chosen = max(models, key=lambda name: average_precision_score(validation.Class, val_score[name]))
    cutoff = float(np.quantile(val_score[chosen], 1 - BUDGET, method="higher"))
    test = test[["Time", "Amount", "Class"]].copy()
    test["alert"] = tests[chosen] > cutoff
    return test, tests, {
        "rows_after_deduplication": len(data), "partition_sizes": [len(train), len(validation), len(test)],
        "fraud_support": [int(train.Class.sum()), int(validation.Class.sum()), int(test.Class.sum())],
        "test_prevalence": float(test.Class.mean()), "metrics": metrics, "selected": chosen,
        "fixed_threshold": cutoff, "fixed_threshold_alerts": int(test.alert.sum()),
        "fixed_threshold_detected": int((test.alert & test.Class.eq(1)).sum()), "review_fraction": BUDGET,
    }


def run():
    data = timed_load(load)
    test, scores, results = benchmark(data)
    fig, ax = figure("Transaction label imbalance across elapsed time", "Hours since first transaction", "Fraudulent records")
    groups = data.assign(hour=data.Time // 3600).groupby("hour").Class.sum()
    groups.plot.bar(ax=ax, color="#17796a", width=.8)
    ax.set_xticks(range(0, len(groups), 6), groups.index[::6].astype(int))
    save(fig, "fraud-support-by-hour", SOURCE)
    fig, ax = figure("Out-of-time precision and recall under extreme imbalance", "Recall", "Precision")
    for name, values in scores.items():
        precision, recall, _ = precision_recall_curve(test.Class, values)
        ax.plot(recall, precision, label=name)
    ax.axhline(results["test_prevalence"], color="#777", linestyle="--", label="Test prevalence")
    ax.legend()
    save(fig, "fraud-pr", SOURCE)
    fig, ax = figure("Review at the same three-per-thousand case budget", "Method", "Fraud cases detected")
    pd.Series({m: v["positives_detected"] for m, v in results["metrics"].items()}).plot.barh(ax=ax, color="#157966")
    save(fig, "budgeted-detection", SOURCE)
    fig, ax = figure("Review burden per test interval at the validation threshold", "Elapsed hours", "Transactions")
    hours = test.assign(hour=test.Time // 3600).groupby("hour").agg(
        flagged=("alert", "sum"), fraud=("Class", "sum"), reviewed=("Time", "size"),
    )
    hours[["flagged", "fraud"]].plot(ax=ax, marker="o")
    save(fig, "fixed-threshold-drift", SOURCE)
    fig, ax = figure("Log transaction amount in the held-out sample", "log(1 + amount)", "Density")
    for state, subset in test.groupby("Class"):
        ax.hist(np.log1p(subset.Amount), density=True, bins=35, alpha=.56, label="Fraud" if state else "Other")
    ax.legend()
    save(fig, "transaction-amount", SOURCE)
    fig, ax = figure("Risk score distributions for the selected model", "Model score", "Fraction of test class")
    for label in (0, 1):
        values = scores[results["selected"]][test.Class.eq(label)]
        ax.hist(values, bins=29, weights=np.full(len(values), 1 / len(values)),
                alpha=.58, label="Fraud" if label else "Other")
    ax.axvline(results["fixed_threshold"], linestyle="--", color="#9a5a4a", label="Validation threshold")
    ax.legend()
    save(fig, "fraud-score-distributions", SOURCE)
    hours.to_csv(REPORT / "hours.csv", index_label="elapsed_hour")
    report(results)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run()
