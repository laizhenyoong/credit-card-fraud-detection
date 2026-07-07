"""Train the Isolation Forest fraud detector and evaluate it honestly.

Usage: uv run src/train.py
Rationale for every decision in docs/02-isolation-forest.md.

Discipline: the model never sees Class. Labels are used only to evaluate the
trained detector on the held-out (future) test window.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_curve

import plotstyle
from scoring import (
    FEATURE_COLUMNS,
    prepare_features,
    raw_anomaly_score,
    risk_score,
    temporal_split,
)

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
FIGURES = ROOT / "docs" / "figures"

# Alert budget: fraction of traffic we can afford to flag for review.
# 0.5% chosen from the PR curve - recall quadruples vs 0.2% while precision
# holds; the full trade-off table is printed below. See docs/02 §6.
ALERT_BUDGET = 0.005
RISK_THRESHOLD = 1 - ALERT_BUDGET
CANDIDATE_BUDGETS = [0.001, 0.002, 0.005, 0.01, 0.02]


def main() -> None:
    MODELS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(ROOT / "data" / "creditcard.csv")
    train_df, test_df = temporal_split(df)
    print(f"train: {len(train_df):,} rows ({int(train_df.Class.sum())} fraud), "
          f"hours {train_df.Time.min()/3600:.1f}-{train_df.Time.max()/3600:.1f}")
    print(f"test:  {len(test_df):,} rows ({int(test_df.Class.sum())} fraud), "
          f"hours {test_df.Time.min()/3600:.1f}-{test_df.Time.max()/3600:.1f}")

    X_train = prepare_features(train_df)
    X_test = prepare_features(test_df)
    y_test = test_df["Class"].to_numpy()

    # max_samples=1.0: sklearn's default subsample of 256 underfits badly here
    # (measured: 6x worse precision at the operating point - docs/02 §7).
    model = IsolationForest(
        n_estimators=300,
        max_samples=1.0,
        random_state=42,
        n_jobs=-1,
    ).fit(X_train)

    # Reference distribution for the percentile-based risk score
    raw_train = raw_anomaly_score(model, X_train)
    reference = np.sort(raw_train)

    raw_test = raw_anomaly_score(model, X_test)
    risk_test = risk_score(raw_test, reference)
    flagged = risk_test >= RISK_THRESHOLD

    # ---- Evaluation (labels used here, and only here) ----
    ap = average_precision_score(y_test, raw_test)
    fraud_rate = y_test.mean()
    tp = int((flagged & (y_test == 1)).sum())
    fp = int((flagged & (y_test == 0)).sum())
    fn = int((~flagged & (y_test == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    print(f"\naverage precision (PR-AUC): {ap:.3f}  "
          f"(random-guess baseline = test fraud rate = {fraud_rate:.4f})")

    print("\noperating points by alert budget (threshold set on train percentile):")
    print(f"  {'budget':>7} {'risk >=':>8} {'flagged':>8} {'TP':>4} {'FP':>5} "
          f"{'precision':>10} {'recall':>7}")
    for budget in CANDIDATE_BUDGETS:
        thr = 1 - budget
        f = risk_test >= thr
        b_tp = int((f & (y_test == 1)).sum())
        b_fp = int((f & (y_test == 0)).sum())
        b_prec = b_tp / f.sum() if f.sum() else 0.0
        b_rec = b_tp / y_test.sum()
        marker = "  <- deployed" if budget == ALERT_BUDGET else ""
        print(f"  {budget:>7.2%} {thr:>8} {int(f.sum()):>8} {b_tp:>4} {b_fp:>5} "
              f"{b_prec:>10.1%} {b_rec:>7.1%}{marker}")

    # Which features drive the anomaly score? (checks increment 1's prediction)
    corr = {c: abs(float(pd.Series(raw_test).corr(X_test[c].reset_index(drop=True),
                                                  method="spearman")))
            for c in FEATURE_COLUMNS}
    top = sorted(corr.items(), key=lambda kv: kv[1], reverse=True)[:5]
    print("\ntop |spearman| correlation of anomaly score with features:")
    for name, value in top:
        print(f"  {name}: {value:.2f}")

    plot_score_distribution(risk_test, y_test)
    plot_pr_curve(y_test, raw_test, ap, precision, recall, fraud_rate)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "average_precision": round(ap, 4),
        "alert_budget": ALERT_BUDGET,
        "operating_point": {"flagged": int(flagged.sum()), "tp": tp, "fp": fp, "fn": fn,
                            "precision": round(precision, 4), "recall": round(recall, 4)},
        "top_score_correlations": {k: round(v, 3) for k, v in top},
    }
    artifact = {
        "model": model,
        "reference_scores": reference,
        "risk_threshold": RISK_THRESHOLD,
        "feature_columns": FEATURE_COLUMNS,
        "metrics": metrics,
    }
    joblib.dump(artifact, MODELS / "model.joblib", compress=3)
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"\nsaved models/model.joblib and models/metrics.json; figures in docs/figures/")


def plot_score_distribution(risk_test: np.ndarray, y_test: np.ndarray) -> None:
    plotstyle.apply()
    bins = np.linspace(0, 1, 60)
    legit, fraud = risk_test[y_test == 0], risk_test[y_test == 1]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(legit, bins=bins, weights=np.full(len(legit), 1 / len(legit)),
            color=plotstyle.LEGIT, alpha=0.55, label=f"legitimate ({len(legit):,})")
    ax.hist(fraud, bins=bins, weights=np.full(len(fraud), 1 / len(fraud)),
            color=plotstyle.FRAUD, alpha=0.55, label=f"fraud ({len(fraud):,})")
    ax.axvline(RISK_THRESHOLD, color=plotstyle.INK, linewidth=1, linestyle="--")
    ax.annotate(f"alert threshold ({RISK_THRESHOLD})", xy=(RISK_THRESHOLD, 0.5),
                xytext=(0.55, 0.55), color=plotstyle.INK, fontsize=9,
                arrowprops={"arrowstyle": "->", "color": plotstyle.MUTED})
    ax.set_yscale("log")
    ax.set_title("Risk score by class (test window, fraction of each class, log y)",
                 loc="left", fontweight="bold")
    ax.set_xlabel("risk score (percentile vs training traffic)")
    ax.set_ylabel("fraction of class")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "score_distribution.png", dpi=150)
    plt.close(fig)


def plot_pr_curve(y_test, raw_test, ap, op_precision, op_recall, fraud_rate) -> None:
    plotstyle.apply()
    precision, recall, _ = precision_recall_curve(y_test, raw_test)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(recall, precision, color=plotstyle.LEGIT, linewidth=2,
            label=f"Isolation Forest (AP = {ap:.3f})")
    ax.scatter([op_recall], [op_precision], color=plotstyle.FRAUD, s=60, zorder=3,
               label=f"operating point ({ALERT_BUDGET:.1%} alert budget)")
    ax.axhline(fraud_rate, color=plotstyle.MUTED, linewidth=1, linestyle="--",
               label=f"random guess (precision = {fraud_rate:.4f})")
    ax.set_title("Precision-recall on the held-out future window",
                 loc="left", fontweight="bold")
    ax.set_xlabel("recall (fraction of fraud caught)")
    ax.set_ylabel("precision (fraction of alerts that are fraud)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "pr_curve.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
