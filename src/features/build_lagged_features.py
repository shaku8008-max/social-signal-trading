from pathlib import Path

import pandas as pd

INPUT_PATH = Path("data/final/dataset_with_trends.csv")
OUTPUT_PATH = Path("data/final/dataset_with_trends_lagged.csv")

LAG_FEATURES = {
    "return_1d": [1, 2],
    "vix_close": [1, 2],
    "tnx_close": [1],
    "gold_oil_ratio": [1],
    "panic_score": [1],
    "optimism_score": [1],
    "search_divergence": [1],
}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(INPUT_PATH, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def add_lagged_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    for column_name, lags in LAG_FEATURES.items():
        for lag in lags:
            lagged_column_name = f"{column_name}_lag{lag}"
            df[lagged_column_name] = df[column_name].shift(lag)

    return df


def main() -> None:
    df = load_data()
    lagged_df = add_lagged_features(df)

    lagged_df = lagged_df.dropna().reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    lagged_df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved lagged dataset to: {OUTPUT_PATH}")
    print(f"Dataset shape: {lagged_df.shape}")
    print(lagged_df.head())


if __name__ == "__main__":
    main()