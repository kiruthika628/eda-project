"""
outlier_detection.py
--------------------
Detects outliers using IQR and Z-score methods,
then plots box plots for visual inspection.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

NUMERIC_COLS = ["price", "house_size_sqft", "bedrooms", "age_years", "distance_km"]


def detect_outliers(df: pd.DataFrame) -> set:
    """Returns set of row indices flagged as outliers."""
    print("=" * 60)
    print("OUTLIER DETECTION")
    print("=" * 60)

    outlier_rows = set()
    for col in NUMERIC_COLS:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        lo, hi = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        iqr_mask = (df[col] < lo) | (df[col] > hi)
        z_mask   = np.abs(stats.zscore(df[col])) > 3

        print(f"  {col:22s} | IQR outliers: {iqr_mask.sum():3d} | Z>3: {z_mask.sum()}")
        outlier_rows.update(df[iqr_mask].index.tolist())

    print(f"\n  Total unique outlier rows: {len(outlier_rows)}")
    return outlier_rows


def plot_boxplots(df: pd.DataFrame, save: bool = True) -> None:
    fig, axes = plt.subplots(1, len(NUMERIC_COLS), figsize=(18, 4))
    fig.suptitle("Box Plots — Outlier Detection", fontsize=14, fontweight="bold")

    for ax, col in zip(axes, NUMERIC_COLS):
        ax.boxplot(df[col], patch_artist=True,
                   boxprops=dict(facecolor="#c7d2fe"),
                   medianprops=dict(color="#6366f1", lw=2))
        ax.set_title(col.replace("_", " ").title(), fontsize=9)

    plt.tight_layout()
    if save:
        plt.savefig("02_boxplots.png", bbox_inches="tight")
        print("✅ Saved: 02_boxplots.png")
    plt.show()


if __name__ == "__main__":
    from data_loader import generate_data
    df = generate_data()
    outliers = detect_outliers(df)
    plot_boxplots(df)
    print("\nOutlier row indices:", sorted(outliers)[:10], "...")