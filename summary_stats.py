"""
summary_stats.py
----------------
Prints basic inspection and full statistical summary of the dataset.
"""

import pandas as pd
import numpy as np
from scipy import stats


NUMERIC_COLS = ["price", "house_size_sqft", "bedrooms", "age_years", "distance_km"]


def inspect(df: pd.DataFrame) -> None:
    print("=" * 60)
    print("DATASET INSPECTION")
    print("=" * 60)
    print(f"\n  Shape       : {df.shape}")
    print(f"  Missing     : {df.isnull().sum().sum()} values")
    print(f"  Duplicates  : {df.duplicated().sum()}")
    print("\n  Data Types:\n", df.dtypes.to_string())
    print("\n  First 5 Rows:\n", df.head().to_string())


def statistical_summary(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("STATISTICAL SUMMARY")
    print("=" * 60)
    print(df.describe().round(2).to_string())

    print("\n  Skewness:")
    for col in NUMERIC_COLS:
        sk = df[col].skew()
        flag = "  ⚠️  consider log-transform" if abs(sk) > 0.75 else ""
        print(f"    {col:22s}: {sk:+.3f}{flag}")

    print("\n  Kurtosis:")
    for col in NUMERIC_COLS:
        print(f"    {col:22s}: {df[col].kurt():+.3f}")


def normality_tests(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("NORMALITY TESTS (Shapiro-Wilk)")
    print("=" * 60)
    for col in NUMERIC_COLS:
        sample = df[col].sample(min(len(df), 5000), random_state=42)
        stat, p = stats.shapiro(sample)
        result = "✅ Normal" if p > 0.05 else "❌ Not normal"
        print(f"  {col:22s}: W={stat:.4f}  p={p:.4f}  →  {result}")


def group_statistics(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("GROUP-WISE STATISTICS")
    print("=" * 60)

    print("\n  Price by Neighbourhood:")
    print(df.groupby("neighbourhood")["price"]
            .agg(["mean", "median", "std", "count"])
            .rename(columns=str.title).round(0).to_string())

    print("\n  Price by Bedroom Count:")
    print(df.groupby("bedrooms")["price"]
            .agg(["mean", "median", "count"])
            .rename(columns=str.title).round(0).to_string())


if __name__ == "__main__":
    from data_loader import generate_data
    df = generate_data()
    inspect(df)
    statistical_summary(df)
    normality_tests(df)
    group_statistics(df)