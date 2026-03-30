from pathlib import Path

import pandas as pd

MARKET_DATA_PATH = Path("data/final/dataset.csv")
TRENDS_DATA_PATH = Path("data/raw/trends/google_trends.csv")
OUTPUT_PATH = Path("data/final/dataset_with_trends.csv")


def load_market_data() -> pd.DataFrame:
    df = pd.read_csv(MARKET_DATA_PATH, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def load_trends_data() -> pd.DataFrame:
    df = pd.read_csv(TRENDS_DATA_PATH, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def build_trends_features(trends_df: pd.DataFrame) -> pd.DataFrame:
    df = trends_df.copy()

    df["panic_score"] = df[["stock_market_crash", "recession"]].mean(axis=1)
    df["optimism_score"] = df[["buy_stocks", "bull_market"]].mean(axis=1)
    df["search_divergence"] = df["panic_score"] - df["optimism_score"]

    return df[["Date", "panic_score", "optimism_score", "search_divergence"]]


def merge_daily_with_monthly(
    market_df: pd.DataFrame, trends_features_df: pd.DataFrame
) -> pd.DataFrame:
    merged_df = pd.merge_asof(
        market_df.sort_values("Date"),
        trends_features_df.sort_values("Date"),
        on="Date",
        direction="backward",
    )

    merged_df[["panic_score", "optimism_score", "search_divergence"]] = (
        merged_df[["panic_score", "optimism_score", "search_divergence"]].ffill()
    )

    merged_df = merged_df.dropna().reset_index(drop=True)
    return merged_df


def main() -> None:
    market_df = load_market_data()
    trends_df = load_trends_data()

    trends_features_df = build_trends_features(trends_df)
    final_df = merge_daily_with_monthly(market_df, trends_features_df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved merged dataset to: {OUTPUT_PATH}")
    print(f"Dataset shape: {final_df.shape}")
    print(final_df.head())


if __name__ == "__main__":
    main()