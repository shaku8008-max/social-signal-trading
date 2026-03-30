from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw/market")
OUTPUT_PATH = Path("data/final/dataset.csv")


def load_close_data(file_name: str, column_name: str) -> pd.DataFrame:
    file_path = RAW_DIR / file_name
    df = pd.read_csv(file_path, parse_dates=["Date"])

    # Prefer Adj Close when available, otherwise use Close
    price_col = "Adj Close" if "Adj Close" in df.columns else "Close"

    df = df[["Date", price_col]].copy()
    df = df.rename(columns={price_col: column_name})
    return df


def build_dataset() -> pd.DataFrame:
    spy = load_close_data("spy.csv", "spy_close")
    vix = load_close_data("vix.csv", "vix_close")
    tnx = load_close_data("tnx.csv", "tnx_close")
    gold = load_close_data("gold.csv", "gold_close")
    oil = load_close_data("oil.csv", "oil_close")

    df = spy.merge(vix, on="Date", how="inner")
    df = df.merge(tnx, on="Date", how="inner")
    df = df.merge(gold, on="Date", how="inner")
    df = df.merge(oil, on="Date", how="inner")

    df = df.sort_values("Date").reset_index(drop=True)

    # Basic market features
    df["return_1d"] = df["spy_close"].pct_change()
    df["volatility_5d"] = df["return_1d"].rolling(window=5).std()
    df["gold_oil_ratio"] = df["gold_close"] / df["oil_close"]

    # Direction targets
    df["target_1d"] = (df["spy_close"].shift(-1) > df["spy_close"]).astype(int)
    df["target_3d"] = (df["spy_close"].shift(-3) > df["spy_close"]).astype(int)
    df["target_5d"] = (df["spy_close"].shift(-5) > df["spy_close"]).astype(int)

    # Remove rows with missing feature/target values
    df = df.dropna().reset_index(drop=True)

    return df


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = build_dataset()
    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved final dataset to: {OUTPUT_PATH}")
    print(f"Dataset shape: {df.shape}")
    print(df.head())


if __name__ == "__main__":
    main()