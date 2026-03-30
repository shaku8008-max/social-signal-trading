from pathlib import Path
import yfinance as yf

START_DATE = "2015-01-01"
END_DATE = None  # None means up to today

TICKERS = {
    "spy": "SPY",
    "vix": "^VIX",
    "tnx": "^TNX",
    "gold": "GC=F",
    "oil": "CL=F",
}

OUTPUT_DIR = Path("data/raw/market")


def fetch_and_save_market_data() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, ticker in TICKERS.items():
        print(f"Downloading {ticker}...")
        df = yf.download(
            ticker,
            start=START_DATE,
            end=END_DATE,
            interval="1d",
            auto_adjust=False,
            progress=False,
        )

        if df.empty:
            print(f"No data returned for {ticker}")
            continue

        df = df.reset_index()
        df.columns = [str(col) if not isinstance(col, tuple) else col[0] for col in df.columns]
        df.to_csv(OUTPUT_DIR / f"{name}.csv", index=False)
        print(f"Saved: {OUTPUT_DIR / f'{name}.csv'}")


if __name__ == "__main__":
    fetch_and_save_market_data()