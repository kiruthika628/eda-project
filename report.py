"""
report.py
---------
Generates a structured text report summarising all EDA findings.
Saves output to eda_report.txt
"""

import pandas as pd
from scipy import stats
from sklearn.preprocessing import LabelEncoder

NUMERIC_COLS = ["price", "house_size_sqft", "bedrooms", "age_years", "distance_km"]


def generate_report(df: pd.DataFrame, outlier_count: int = 0) -> str:
    df_enc = df.copy()
    df_enc["neighbourhood_enc"] = LabelEncoder().fit_transform(df["neighbourhood"])
    corr = df_enc[NUMERIC_COLS + ["neighbourhood_enc"]].corr()

    skew_price = df["price"].skew()

    report = f"""
╔══════════════════════════════════════════════════════════════╗
║         EDA STRUCTURED REPORT — HOUSE PRICES DATASET         ║
╚══════════════════════════════════════════════════════════════╝

Dataset     : {df.shape[0]} rows × {df.shape[1]} columns
Target      : price  (${df.price.min():,.0f} – ${df.price.max():,.0f})
Missing     : {df.isnull().sum().sum()} values (0%)
Outliers    : {outlier_count} rows flagged

── KEY FINDINGS ────────────────────────────────────────────────

1. STRONGEST PREDICTOR — House Size  (r = {corr.loc["house_size_sqft","price"]:.2f})
   • Every 100 sqft ≈ +$12,000 in price
   • Mean: {df.house_size_sqft.mean():.0f} sqft  |  Std: {df.house_size_sqft.std():.0f} sqft

2. LOCATION PENALTY — Distance to City  (r = {corr.loc["distance_km","price"]:.2f})
   • Within  5 km : avg ${df[df.distance_km <= 5 ].price.mean():,.0f}
   • Beyond 25 km : avg ${df[df.distance_km > 25].price.mean():,.0f}

3. BEDROOM PREMIUM — Bedrooms  (r = {corr.loc["bedrooms","price"]:.2f})
   • 3-bed avg : ${df[df.bedrooms==3].price.mean():,.0f}
   • 4-bed avg : ${df[df.bedrooms==4].price.mean():,.0f}
   • Premium   : {((df[df.bedrooms==4].price.mean()/df[df.bedrooms==3].price.mean())-1)*100:.1f}%

4. AGE EFFECT — Property Age  (r = {corr.loc["age_years","price"]:.2f})
   • < 10 yrs : avg ${df[df.age_years < 10].price.mean():,.0f}
   • > 40 yrs : avg ${df[df.age_years > 40].price.mean():,.0f}

5. NEIGHBOURHOOD MULTIPLIER
   • Premium  : ${df[df.neighbourhood=="Premium" ].price.mean():,.0f}
   • Suburban : ${df[df.neighbourhood=="Suburban"].price.mean():,.0f}
   • Standard : ${df[df.neighbourhood=="Standard"].price.mean():,.0f}

── RECOMMENDATIONS ─────────────────────────────────────────────

  ✔  Log-transform `price` before ML (skewness = {skew_price:.2f})
  ✔  One-hot encode `neighbourhood` (3 levels)
  ✔  Engineer: price_per_sqft, distance_bucket
  ✔  Review {outlier_count} outlier records before training
  ✔  Standardise numeric features (StandardScaler / RobustScaler)

── OUTPUT CHARTS ───────────────────────────────────────────────

  01_univariate.png        Histograms for all features
  02_boxplots.png          Box plots / outlier detection
  03_bivariate.png         Scatter plots vs price (by neighbourhood)
  04_correlation.png       Pearson correlation heatmap
  05_feature_importance.png  |r| bar chart vs price
  06_group_analysis.png    Box plots by neighbourhood & bedrooms
  07_pairplot.png          Full pair plot

══════════════════════════════════════════════════════════════════
"""
    return report


if __name__ == "__main__":
    from data_loader import generate_data
    from outlier_detection import detect_outliers

    df = generate_data()
    outliers = detect_outliers(df)
    report = generate_report(df, outlier_count=len(outliers))

    print(report)
    with open("eda_report.txt", "w") as f:
        f.write(report)
    print("✅ Report saved: eda_report.txt")