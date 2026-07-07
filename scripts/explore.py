"""Increment 1 hands-on: visualize the claims made in docs/01-dataset-and-problem.md.

Produces three figures in docs/figures/:
  1. volume_over_time.png   - day/night cycle; why the train/test split must be temporal
  2. amount_by_class.png    - fraud amounts are bimodal (card-testing vs cash-out)
  3. feature_separation.png - which V-features actually separate fraud from normal
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FIGURES = ROOT / "docs" / "figures"

# Palette (validated, light mode): legit = blue, fraud = red
LEGIT, FRAUD = "#2a78d6", "#e34948"
SURFACE, INK, MUTED, GRID, BASELINE = "#fcfcfb", "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": BASELINE,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlecolor": INK,
    "font.family": "sans-serif",
    "font.size": 10,
})


def fig_volume_over_time(df: pd.DataFrame) -> None:
    """Hourly volume shows two day/night cycles; fraud gets its own panel
    (492 vs 284k would be invisible on a shared scale, and dual axes are banned)."""
    hour = (df["Time"] // 3600).astype(int)
    volume = df.groupby(hour).size()
    fraud = df[df["Class"] == 1].groupby(hour).size().reindex(volume.index, fill_value=0)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
    ax1.plot(volume.index, volume.values, color=LEGIT, linewidth=2)
    ax1.set_title("Transactions per hour — the day/night cycle", loc="left", fontweight="bold")
    ax1.set_ylabel("all transactions")
    ax1.set_ylim(bottom=0)

    ax2.bar(fraud.index, fraud.values, color=FRAUD, width=0.8)
    ax2.set_title("Fraud per hour — no quiet season", loc="left", fontweight="bold")
    ax2.set_ylabel("fraud count")
    ax2.set_xlabel("hours since first transaction (48h total)")
    ax2.set_xticks(range(0, 49, 6))

    for ax in (ax1, ax2):
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIGURES / "volume_over_time.png", dpi=150)
    plt.close(fig)


def fig_amount_by_class(df: pd.DataFrame) -> None:
    """Overlaid amount distributions on a log scale, density-normalized because
    the classes differ 578x in size. Shows the bimodal fraud pattern.

    Zero-amount transactions (card authorization checks) are excluded: they have
    no place on a log axis, and clipping them into the first bin fabricates a spike.
    """
    zeros = df[df["Amount"] == 0].groupby("Class").size()
    print(f"excluded zero-amount transactions: legit={zeros.get(0, 0)}, fraud={zeros.get(1, 0)}")

    positive = df[df["Amount"] > 0]
    bins = np.logspace(-2, 4.5, 60)
    legit_amt = positive.loc[positive["Class"] == 0, "Amount"]
    fraud_amt = positive.loc[positive["Class"] == 1, "Amount"]

    # Normalize to fraction-of-class per bin, not density: density is per linear
    # euro, which visually inflates the ultra-narrow leftmost bins on a log axis.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(legit_amt, bins=bins, weights=np.full(len(legit_amt), 1 / len(legit_amt)),
            color=LEGIT, alpha=0.55, label=f"legitimate ({len(legit_amt):,})")
    fraud_heights, _, _ = ax.hist(
        fraud_amt, bins=bins, weights=np.full(len(fraud_amt), 1 / len(fraud_amt)),
        color=FRAUD, alpha=0.55, label=f"fraud ({len(fraud_amt):,})")
    ax.set_xscale("log")
    ax.set_title("Transaction amount by class (log scale, fraction of each class)",
                 loc="left", fontweight="bold")
    ax.set_xlabel("amount, EUR")
    ax.set_ylabel("fraction of class")
    ax.legend(frameon=False)
    spike_height = fraud_heights[np.searchsorted(bins, 1.0) - 1]
    ax.annotate("€1 card-testing spike", xy=(1.0, spike_height),
                xytext=(0.03, spike_height * 0.85), color=INK, fontsize=9,
                arrowprops={"arrowstyle": "->", "color": MUTED})
    fig.tight_layout()
    fig.savefig(FIGURES / "amount_by_class.png", dpi=150)
    plt.close(fig)


def fig_feature_separation(df: pd.DataFrame) -> pd.Series:
    """Rank V-features by standardized mean difference between classes, then show
    the top 4 separators and bottom 2 - the signal an anomaly detector can exploit."""
    v_cols = [c for c in df.columns if c.startswith("V")]
    legit, fraud = df[df["Class"] == 0], df[df["Class"] == 1]
    separation = pd.Series(
        {c: abs(fraud[c].mean() - legit[c].mean()) / df[c].std() for c in v_cols}
    ).sort_values(ascending=False)

    show = list(separation.index[:4]) + list(separation.index[-2:])
    fig, axes = plt.subplots(2, 3, figsize=(11, 6))
    for ax, col in zip(axes.flat, show):
        # Bin range must cover the fraud tail too, and out-of-range points are
        # dropped rather than clipped - clipping stacks them into a fake edge bar.
        lo = min(legit[col].quantile(0.001), fraud[col].quantile(0.005))
        hi = max(legit[col].quantile(0.999), fraud[col].quantile(0.995))
        bins = np.linspace(lo, hi, 50)
        ax.hist(legit[col], bins=bins, density=True, color=LEGIT, alpha=0.55)
        ax.hist(fraud[col], bins=bins, density=True, color=FRAUD, alpha=0.55)
        strength = "strong" if separation[col] > 1 else "weak"
        ax.set_title(f"{col} — {strength} (sep {separation[col]:.1f})", loc="left", fontsize=10)
        ax.set_yticks([])
    fig.suptitle("Where fraud is visibly different: top-4 vs bottom-2 separating features",
                 x=0.01, ha="left", fontweight="bold")
    fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=LEGIT, alpha=0.55),
                        plt.Rectangle((0, 0), 1, 1, color=FRAUD, alpha=0.55)],
               labels=["legitimate", "fraud"], loc="upper right", frameon=False, ncols=2)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES / "feature_separation.png", dpi=150)
    plt.close(fig)
    return separation


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "creditcard.csv")

    fig_volume_over_time(df)
    fig_amount_by_class(df)
    separation = fig_feature_separation(df)

    print("figures written to docs/figures/")
    print("\nfeature separation ranking (standardized mean difference):")
    print(separation.round(2).to_string())


if __name__ == "__main__":
    main()
