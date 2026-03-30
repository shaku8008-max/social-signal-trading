from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

BASELINE_DATA_PATH = Path("data/final/dataset.csv")
TRENDS_DATA_PATH = Path("data/final/dataset_with_trends.csv")
LAGGED_DATA_PATH = Path("data/final/dataset_with_trends_lagged.csv")

BASELINE_FEATURE_COLUMNS = [
    "return_1d",
    "volatility_5d",
    "vix_close",
    "tnx_close",
    "gold_oil_ratio",
]

TRENDS_FEATURE_COLUMNS = [
    "return_1d",
    "volatility_5d",
    "vix_close",
    "tnx_close",
    "gold_oil_ratio",
    "panic_score",
    "optimism_score",
    "search_divergence",
]

LAGGED_FEATURE_COLUMNS = [
    "return_1d",
    "volatility_5d",
    "vix_close",
    "tnx_close",
    "gold_oil_ratio",
    "panic_score",
    "optimism_score",
    "search_divergence",
    "return_1d_lag1",
    "return_1d_lag2",
    "vix_close_lag1",
    "vix_close_lag2",
    "tnx_close_lag1",
    "gold_oil_ratio_lag1",
    "panic_score_lag1",
    "optimism_score_lag1",
    "search_divergence_lag1",
]

TARGET_COLUMN = "target_1d"


def load_data(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def time_split(df: pd.DataFrame, split_ratio: float = 0.8):
    split_index = int(len(df) * split_ratio)
    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()
    return train_df, test_df


def get_scale_pos_weight(y_train: pd.Series) -> float:
    class_counts = y_train.value_counts().to_dict()
    negative_count = class_counts.get(0, 0)
    positive_count = class_counts.get(1, 0)

    if positive_count == 0:
        return 1.0

    return negative_count / positive_count


def train_and_evaluate(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    model_name: str,
) -> None:
    train_df, test_df = time_split(df)

    X_train = train_df[feature_columns]
    X_test = test_df[feature_columns]
    y_train = train_df[target_column]
    y_test = test_df[target_column]

    # Standard scaling is not required for XGBoost, but keeping the pipeline
    # consistent is fine. You could also remove scaling later and compare.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    scale_pos_weight = get_scale_pos_weight(y_train)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        scale_pos_weight=scale_pos_weight,
    )

    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)

    print("=" * 70)
    print(f"Model: {model_name}")
    print(f"Algorithm: XGBoost")
    print(f"Target: {target_column}")
    print(f"Number of features: {len(feature_columns)}")
    print(f"Features used: {feature_columns}")
    print(f"Train size: {len(train_df)}")
    print(f"Test size: {len(test_df)}")
    print(f"scale_pos_weight: {scale_pos_weight:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("=" * 70)
    print()


def main() -> None:
    baseline_df = load_data(BASELINE_DATA_PATH)
    trends_df = load_data(TRENDS_DATA_PATH)
    lagged_df = load_data(LAGGED_DATA_PATH)

    train_and_evaluate(
        df=baseline_df,
        feature_columns=BASELINE_FEATURE_COLUMNS,
        target_column=TARGET_COLUMN,
        model_name="Baseline Market Features",
    )

    train_and_evaluate(
        df=trends_df,
        feature_columns=TRENDS_FEATURE_COLUMNS,
        target_column=TARGET_COLUMN,
        model_name="Market + Google Trends Features",
    )

    train_and_evaluate(
        df=lagged_df,
        feature_columns=LAGGED_FEATURE_COLUMNS,
        target_column=TARGET_COLUMN,
        model_name="Market + Google Trends + Lagged Features",
    )


if __name__ == "__main__":
    main()