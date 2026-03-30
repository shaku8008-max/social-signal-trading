from pathlib import Path
from time import sleep

import pandas as pd
from pytrends.request import TrendReq

OUTPUT_DIR = Path("data/raw/trends")
OUTPUT_PATH = OUTPUT_DIR / "google_trends.csv"

KEYWORDS = [
    "stock market crash",
    "recession",
    "buy stocks",
    "bull market",
]

START_DATE = "2015-01-01"
END_DATE = pd.Timestamp.today().strftime("%Y-%m-%d")
TIMEFRAME = f"{START_DATE} {END_DATE}"


def clean_column_name(name: str) -> str:
    return (
        name.lower()
        .strip()
        .replace(" ", "_")
        .replace("-", "_")
    )


def fetch_keyword_trend(pytrends: TrendReq, keyword: str) -> pd.DataFrame:
    pytrends.build_payload(
        kw_list=[keyword],
        cat=0,
        timeframe=TIMEFRAME,
        geo="",
        gprop="",
    )

    df = pytrends.interest_over_time()

    if df.empty:
        raise ValueError(f"No Google Trends data returned for keyword: {keyword}")

    if "isPartial" in df.columns:
        df = df.drop(columns=["isPartial"])

    df = df.reset_index()
    df = df.rename(columns={"date": "Date", keyword: clean_column_name(keyword)})

    return df


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pytrends = TrendReq(hl="en-US", tz=360)

    merged_df = None

    for keyword in KEYWORDS:
        print(f"Fetching Google Trends data for: {keyword}")
        try:
            keyword_df = fetch_keyword_trend(pytrends, keyword)

            if merged_df is None:
                merged_df = keyword_df
            else:
                merged_df = merged_df.merge(keyword_df, on="Date", how="outer")

            sleep(2)

        except Exception as e:
            print(f"Failed for '{keyword}': {e}")

    if merged_df is None or merged_df.empty:
        raise ValueError("No Google Trends data was fetched successfully.")

    merged_df = merged_df.sort_values("Date").reset_index(drop=True)
    merged_df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved Google Trends data to: {OUTPUT_PATH}")
    print(f"Dataset shape: {merged_df.shape}")
    print(merged_df.head())


if __name__ == "__main__":
    main()