"""
data_loader.py
--------------
Generates the synthetic house prices dataset.
To use your own data, replace generate_data() with:
    df = pd.read_csv("your_file.csv")
"""

import pandas as pd
import numpy as np


def generate_data(n: int = 150, seed: int = 42) -> pd.DataFrame:
    np.random.seed(seed)

    neighbourhoods = np.random.choice(
        ["Premium", "Suburban", "Standard"], n, p=[0.30, 0.37, 0.33]
    )
    neigh_base = {"Premium": 480_000, "Suburban": 300_000, "Standard": 175_000}

    size     = np.random.normal(2150, 680, n).clip(800, 4500).round()
    bedrooms = np.random.choice([1, 2, 3, 4, 5, 6], n,
                                 p=[0.03, 0.19, 0.41, 0.25, 0.09, 0.03])
    age      = np.random.exponential(18, n).clip(1, 60).round()
    distance = np.random.exponential(15, n).clip(0.5, 45).round(1)

    price = (
        size * 120
        + bedrooms * 18_000
        - age * 2_500
        - distance * 5_500
        + np.array([neigh_base[nb] for nb in neighbourhoods])
        + np.random.normal(0, 35_000, n)
    ).clip(100_000, 950_000).round(-3)

    df = pd.DataFrame({
        "house_size_sqft": size.astype(int),
        "bedrooms":        bedrooms,
        "age_years":       age.astype(int),
        "distance_km":     distance,
        "neighbourhood":   neighbourhoods,
        "price":           price.astype(int),
    })
    return df


if __name__ == "__main__":
    df = generate_data()
    print(df.shape)
    print(df.head())
    df.to_csv("house_prices.csv", index=False)
    print("Saved: house_prices.csv")