# 📊 Social Signal Trading

A machine learning project that predicts short-term stock market direction using **market data + social sentiment signals**.

---

## 🚀 Overview

This project explores whether **non-traditional signals** like:
- Google search trends
- News sentiment
- Market fear indicators

can improve stock market prediction.

We combine these with traditional features like:
- Returns
- Volatility
- VIX
- Treasury yields
- Commodity ratios

---

## 🧠 Key Idea

> Markets are driven not just by price, but by **human behavior and sentiment**.

We test whether **social signals + market dynamics** improve predictive power.

---

## 📁 Project Structure
social-signal-trading/
│
├── data/
│ ├── raw/
│ │ ├── market/
│ │ ├── trends/
│ │ └── news/
│ ├── processed/
│ └── final/
│
├── src/
│ ├── data/
│ │ ├── fetch_market_data.py
│ │ ├── fetch_google_trends.py
│ │ └── fetch_news_data.py
│ │
│ ├── features/
│ │ ├── build_market_features.py
│ │ └── merge_trends_features.py
│ │
│ ├── models/
│ │ ├── train_baseline_model.py
│ │ ├── train_enhanced_baseline_model.py
│ │ ├── train_lightgbm_model.py
│ │ ├── train_catboost_model.py
│ │ └── train_lightgbm_feature_importance.py
│
├── outputs/
│ ├── reports/
│ └── plots/
│
├── .env
├── requirements.txt
└── README.md


---

## 📊 Data Sources (All FREE)

- Yahoo Finance (market data)
- Google Trends (search interest)
- NewsAPI (news headlines)
- Derived sentiment (VADER)

---

## ⚙️ Features Used

### 📉 Market Features
- Daily returns
- Rolling mean (3d, 5d)
- Volatility
- VIX changes
- Treasury yield changes
- Gold/Oil ratio

### 🌍 Social Signals
- Panic score (e.g., “recession”, “crash”)
- Optimism score (e.g., “bull market”)
- Search divergence
- News sentiment
- News volume

### 🔁 Engineered Features
- Lagged features (momentum)
- Interaction features (e.g., sentiment × returns)

---

## 🤖 Models Used

- Logistic Regression (baseline)
- Enhanced Logistic Regression
- LightGBM
- CatBoost

---

## 📈 Results

| Model        | Accuracy |
|-------------|--------|
| Baseline LR | ~0.51–0.57 |
| LightGBM    | ~0.50–0.53 |
| CatBoost    | ~0.47–0.48 |

👉 Prediction is **hard**, performance is near random (~50%)

---

## 🔍 Key Insights

### 1. Momentum dominates
Short-term returns and rolling averages are highly predictive.

### 2. Changes matter more than levels
- ΔVIX > VIX
- ΔTNX > TNX

### 3. Social signals alone are weak
But…

### 4. Interaction features are powerful
Top feature:
```
divergence_x_return
```

👉 Market + behavior together works best

---

## 📊 Feature Importance Highlights

Top features included:
- divergence_x_return
- return_mean_5d
- vix_change_1d
- tnx_change_1d
- gold_oil_ratio_change_1d

---

## ⚠️ Limitations

- No intraday data
- Limited sentiment depth
- No backtesting yet
- Market is inherently noisy

---

## 🧪 Future Improvements

- Add Reddit sentiment
- Add Twitter/X signals
- Use LSTM / time-series models
- Add trading backtest
- Feature selection optimization

---

## 🛠️ Setup

### 1. Clone repo
```bash
git clone https://github.com/YOUR_USERNAME/social-signal-trading.git
cd social-signal-trading

Create virtual environment
python -m venv venv
source venv/bin/activate

Add API key
NEWS_API_KEY=your_api_key_here


Run Pipeline
python src/data/fetch_market_data.py
python src/data/fetch_google_trends.py
python src/data/fetch_news_data.py

python src/features/build_market_features.py
python src/features/merge_trends_features.py

python src/models/train_lightgbm_model.py
