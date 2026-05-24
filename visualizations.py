"""
visualizations.py
-----------------
All plots:
  - Univariate histograms
  - Bivariate scatter plots
  - Correlation heatmap + feature importance
  - Group box plots
  - Pair plot
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.preprocessing import LabelEncoder

sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.dpi"] = 120

NUMERIC_COLS = ["price", "house_size_sqft", "bedrooms", "age_years", "distance_km"]
PALETTE = {"Premium": "#6366f1", "Suburban": "#f59e0b", "Standard": "#10b981"}


# ── 1. Univariate ──────────────────────────────────────────────

def plot_univariate(df: pd.DataFrame, save: bool = True) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle("Univariate Distributions", fontsize=16, fontweight="bold")

    for ax, col in zip(axes.flat, NUMERIC_COLS):
        ax.hist(df[col], bins=20, color="#6366f1", edgecolor="white", alpha=0.85)
        ax.axvline(df[col].mean(),   color="#ef4444", linestyle="--", lw=1.5,
                   label=f"Mean: {df[col].mean():.0f}")
        ax.axvline(df[col].median(), color="#f59e0b", linestyle=":", lw=1.5,
                   label=f"Median: {df[col].median():.0f}")
        ax.set_title(col.replace("_", " ").title())
        ax.legend(fontsize=7)

    counts = df["neighbourhood"].value_counts()
    axes[1, 2].bar(counts.index, counts.values,
                   color=["#6366f1", "#f59e0b", "#10b981"], edgecolor="white")
    axes[1, 2].set_title("Neighbourhood Distribution")

    plt.tight_layout()
    if save:
        plt.savefig("01_univariate.png", bbox_inches="tight")
        print("✅ Saved: 01_univariate.png")
    plt.show()


# ── 2. Bivariate Scatter ───────────────────────────────────────

def plot_bivariate(df: pd.DataFrame, save: bool = True) -> None:
    pairs = [
        ("house_size_sqft", "Size (sqft)"),
        ("distance_km",     "Distance to City (km)"),
        ("age_years",       "Property Age (years)"),
        ("bedrooms",        "Bedrooms"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle("Bivariate Analysis — Price vs Features", fontsize=15, fontweight="bold")

    for ax, (col, label) in zip(axes.flat, pairs):
        for neigh, grp in df.groupby("neighbourhood"):
            ax.scatter(grp[col], grp["price"] / 1000, alpha=0.65, s=35,
                       color=PALETTE[neigh], label=neigh)
        m, b, r, *_ = stats.linregress(df[col], df["price"])
        x_line = np.linspace(df[col].min(), df[col].max(), 100)
        ax.plot(x_line, (m * x_line + b) / 1000, "k--", lw=1.5, label=f"r={r:.2f}")
        ax.set_xlabel(label)
        ax.set_ylabel("Price (K$)")
        ax.legend(fontsize=8)

    plt.tight_layout()
    if save:
        plt.savefig("03_bivariate.png", bbox_inches="tight")
        print("✅ Saved: 03_bivariate.png")
    plt.show()


# ── 3. Correlation Heatmap ─────────────────────────────────────

def plot_correlation(df: pd.DataFrame, save: bool = True) -> None:
    df_enc = df.copy()
    df_enc["neighbourhood_enc"] = LabelEncoder().fit_transform(df["neighbourhood"])
    corr = df_enc[NUMERIC_COLS + ["neighbourhood_enc"]].corr().round(3)

    print("\n" + "=" * 60)
    print("CORRELATION MATRIX (Pearson)")
    print("=" * 60)
    print(corr.to_string())

    # Heatmap
    plt.figure(figsize=(9, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
                cmap="RdYlBu", center=0, vmin=-1, vmax=1,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title("Correlation Matrix", fontsize=14, fontweight="bold", pad=12)
    plt.tight_layout()
    if save:
        plt.savefig("04_correlation.png", bbox_inches="tight")
        print("✅ Saved: 04_correlation.png")
    plt.show()

    # Feature importance
    corr_price = corr["price"].drop("price").abs().sort_values(ascending=False)
    print("\n🏆 Feature |r| with Price:\n", corr_price.to_string())

    plt.figure(figsize=(8, 4))
    bar_colors = ["#6366f1" if corr["price"][c] > 0 else "#ef4444"
                  for c in corr_price.index]
    plt.bar(corr_price.index, corr_price.values,
            color=bar_colors, edgecolor="white", width=0.6)
    plt.title("Feature Importance (|Correlation| with Price)", fontweight="bold")
    plt.ylabel("|Pearson r|")
    plt.ylim(0, 1)
    plt.tight_layout()
    if save:
        plt.savefig("05_feature_importance.png", bbox_inches="tight")
        print("✅ Saved: 05_feature_importance.png")
    plt.show()


# ── 4. Group Box Plots ─────────────────────────────────────────

def plot_group_analysis(df: pd.DataFrame, save: bool = True) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Group-Wise Price Analysis", fontsize=14, fontweight="bold")

    fmt = plt.FuncFormatter(lambda x, _: f"${x/1000:.0f}K")

    sns.boxplot(data=df, x="neighbourhood", y="price", palette=PALETTE,
                ax=axes[0], order=["Premium", "Suburban", "Standard"])
    axes[0].set_title("Price by Neighbourhood")
    axes[0].yaxis.set_major_formatter(fmt)

    sns.boxplot(data=df, x="bedrooms", y="price", palette="Blues", ax=axes[1])
    axes[1].set_title("Price by Bedroom Count")
    axes[1].yaxis.set_major_formatter(fmt)

    plt.tight_layout()
    if save:
        plt.savefig("06_group_analysis.png", bbox_inches="tight")
        print("✅ Saved: 06_group_analysis.png")
    plt.show()


# ── 5. Pair Plot ───────────────────────────────────────────────

def plot_pairplot(df: pd.DataFrame, save: bool = True) -> None:
    pair_df = df[["price", "house_size_sqft", "distance_km", "age_years", "neighbourhood"]]
    g = sns.pairplot(pair_df, hue="neighbourhood", palette=PALETTE,
                     plot_kws={"alpha": 0.55, "s": 20}, diag_kind="kde")
    g.fig.suptitle("Pair Plot — Numeric Features", y=1.02,
                   fontsize=14, fontweight="bold")
    if save:
        plt.savefig("07_pairplot.png", bbox_inches="tight")
        print("✅ Saved: 07_pairplot.png")
    plt.show()


if __name__ == "__main__":
    from data_loader import generate_data
    df = generate_data()
    plot_univariate(df)
    plot_bivariate(df)
    plot_correlation(df)
    plot_group_analysis(df)
    plot_pairplot(df)