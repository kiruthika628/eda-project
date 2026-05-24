"""
main.py
-------
Entry point — runs the full EDA pipeline in order.

Usage:
    pip install pandas numpy matplotlib seaborn scipy scikit-learn
    python main.py
"""

from data_loader       import generate_data
from summary_stats     import inspect, statistical_summary, normality_tests, group_statistics
from outlier_detection import detect_outliers, plot_boxplots
from visualizations    import (
    plot_univariate,
    plot_bivariate,
    plot_correlation,
    plot_group_analysis,
    plot_pairplot,
)
from report import generate_report


def main():
    print("\n🚀 Starting EDA Pipeline...\n")

    # 1. Load data
    df = generate_data(n=150, seed=42)

    # 2. Inspect & summarise
    inspect(df)
    statistical_summary(df)
    normality_tests(df)
    group_statistics(df)

    # 3. Outliers
    outliers = detect_outliers(df)
    plot_boxplots(df)

    # 4. Visualisations
    plot_univariate(df)
    plot_bivariate(df)
    plot_correlation(df)
    plot_group_analysis(df)
    plot_pairplot(df)

    # 5. Final report
    report = generate_report(df, outlier_count=len(outliers))
    print(report)
    with open("eda_report.txt", "w") as f:
        f.write(report)
    print("✅ eda_report.txt saved.")
    print("\n✅ EDA Pipeline complete!")


if __name__ == "__main__":
    main()