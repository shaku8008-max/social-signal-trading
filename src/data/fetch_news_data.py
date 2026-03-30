from pathlib import Path
import os

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

OUTPUT_DIR = Path("data/raw/news")
OUTPUT_PATH = OUTPUT_DIR / "news_headlines.csv"

NEWS_API_KEY = os.getenv("NEWS_API_KEY")
BASE_URL = "https://newsapi.org/v2/everything"

QUERY = (
    '("stock market" OR "S&P 500" OR inflation OR recession OR "Federal Reserve") '
    'AND (stocks OR market OR economy)'
)

PAGE_SIZE = 100
MAX_PAGES = 1
SORT_BY = "publishedAt"
LANGUAGE = "en"


def fetch_news_page(page: int) -> dict:
    params = {
        "q": QUERY,
        "apiKey": NEWS_API_KEY,
        "language": LANGUAGE,
        "sortBy": SORT_BY,
        "pageSize": PAGE_SIZE,
        "page": page,
    }

    response = requests.get(BASE_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def parse_articles(json_data: dict) -> list[dict]:
    articles = json_data.get("articles", [])
    parsed_rows = []

    for article in articles:
        parsed_rows.append(
            {
                "source": article.get("source", {}).get("name"),
                "author": article.get("author"),
                "title": article.get("title"),
                "description": article.get("description"),
                "publishedAt": article.get("publishedAt"),
                "url": article.get("url"),
            }
        )

    return parsed_rows


def main() -> None:
    if not NEWS_API_KEY:
        raise ValueError("NEWS_API_KEY not found in .env file")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_rows = []

    for page in range(1, MAX_PAGES + 1):
        print(f"Fetching news page {page}...")
        json_data = fetch_news_page(page)
        rows = parse_articles(json_data)

        if not rows:
            print("No more articles returned.")
            break

        all_rows.extend(rows)

    if not all_rows:
        raise ValueError("No news articles were fetched.")

    df = pd.DataFrame(all_rows)
    df["publishedAt"] = pd.to_datetime(df["publishedAt"], errors="coerce")
    df = df.sort_values("publishedAt").reset_index(drop=True)

    df.to_csv(OUTPUT_PATH, index=False)

    print(f"Saved news data to: {OUTPUT_PATH}")
    print(f"Dataset shape: {df.shape}")
    print(df.head())


if __name__ == "__main__":
    main()