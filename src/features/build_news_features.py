from pathlib import Path

import pandas as pd
from textblob import TextBlob

RAW_NEWS_PATH = Path("data/raw/news/news_headlines.csv")
OUTPUT_PATH = Path("data/processed/news_features.csv")


def load_news_data() -> pd.DataFrame:
    df = pd.read_csv(RAW_NEWS_PATH, parse_dates=["publishedAt"])
    return df


def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def get_sentiment_score(text: str) -> float:
    if not text:
        return 0.0
    return TextBlob(text).sentiment.polarity


def build_article_text(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["title"] = df["title"].apply(clean_text)
    df["description"] = df["description"].apply(clean_text)
    df["article_text"] = (df["title"] + " " + df["description"]).str.strip()
    return df


def build_daily_news_features(df: pd.DataFrame) -> pd.DataFrame:
    df = build_article_text(df)

    df["sentiment_score"] = df["article_text"].apply(get_sentiment_score)
    df["Date"] = df["publishedAt"].dt.floor("D")

    daily_features = (
        df.groupby("Date")
        .agg(
            news_sentiment=("sentiment_score", "mean"),
            news_volume=("article_text", "count"),
        )
        .reset_index()
        .sort_values("Date")
        .reset_index(drop=True)
    )

    return daily_features


def main() -> None:
    df = load_news_data()
    news_features_df = build_daily_news_features(df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    news_features_df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved news features to: {OUTPUT_PATH}")
    print(f"Dataset shape: {news_features_df.shape}")
    print(news_features_df.head())


if __name__ == "__main__":
    main()