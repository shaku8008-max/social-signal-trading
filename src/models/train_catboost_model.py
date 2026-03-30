from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_PATH = Path("data/final/dataset_with_trends_lagged.csv")

TARGET_COLUMN = "target_1d"
THRESHOLD = 0.60


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def add_new_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Rolling / momentum-style features
    df["return_mean_3d"] = df["return_1d"].rolling(window=3).mean()
    df["return_mean_5d"] = df["return_1d"].rolling(window=5).mean()
    df["return_std_3d"] = df["return_1d"].rolling(window=3).std()

    # Recent fear / volatility change features
    df["vix_change_1d"] = df["vix_close"] - df["vix_close_lag1"]
    df["vix_change_2d"] = df["vix_close"] - df["vix_close_lag2"]

    # Yield and ratio change features
    df["tnx_change_1d"] = df["tnx_close"] - df["tnx_close_lag1"]
    df["gold_oil_ratio_change_1d"] = df["gold_oil_ratio"] - df["gold_oil_ratio_lag1"]

    # Social signal change features
    df["panic_change_1d"] = df["panic_score"] - df["panic_score_lag1"]
    df["optimism_change_1d"] = df["optimism_score"] - df["optimism_score_lag1"]
    df["search_divergence_change_1d"] = (
        df["search_divergence"] - df["search_divergence_lag1"]
    )

    # Interaction features
    df["vix_x_return"] = df["vix_close"] * df["return_1d"]
    df["panic_x_vix"] = df["panic_score"] * df["vix_close"]
    df["divergence_x_return"] = df["search_divergence"] * df["return_1d"]

    df = df.dropna().reset_index(drop=True)
    return df


def time_split(df: pd.DataFrame, split_ratio: float = 0.8):
    split_index = int(len(df) * split_ratio)
    train_df = df.iloc[:split_index].copy()
    test_df = df.iloc[split_index:].copy()
    return train_df, test_df


def get_feature_columns() -> list[str]:
    return [
        # Original core features
        "return_1d",
        "volatility_5d",
        "vix_close",
        "tnx_close",
        "gold_oil_ratio",
        "panic_score",
        "optimism_score",
        "search_divergence",
        # Existing lagged features
        "return_1d_lag1",
        "return_1d_lag2",
        "vix_close_lag1",
        "vix_close_lag2",
        "tnx_close_lag1",
        "gold_oil_ratio_lag1",
        "panic_score_lag1",
        "optimism_score_lag1",
        "search_divergence_lag1",
        # New engineered features
        "return_mean_3d",
        "return_mean_5d",
        "return_std_3d",
        "vix_change_1d",
        "vix_change_2d",
        "tnx_change_1d",
        "gold_oil_ratio_change_1d",
        "panic_change_1d",
        "optimism_change_1d",
        "search_divergence_change_1d",
        "vix_x_return",
        "panic_x_vix",
        "divergence_x_return",
    ]


def get_class_weights(y_train: pd.Series) -> list[float]:
    class_counts = y_train.value_counts().to_dict()
    negative_count = class_counts.get(0, 0)
    positive_count = class_counts.get(1, 0)
    total = negative_count + positive_count

    if negative_count == 0 or positive_count == 0:
        return [1.0, 1.0]

    weight_for_0 = total / (2 * negative_count)
    weight_for_1 = total / (2 * positive_count)
    return [weight_for_0, weight_for_1]


def main() -> None:
    df = load_data()
    df = add_new_features(df)

    feature_columns = get_feature_columns()

    train_df, test_df = time_split(df)

    X_train = train_df[feature_columns]
    X_test = test_df[feature_columns]
    y_train = train_df[TARGET_COLUMN]
    y_test = test_df[TARGET_COLUMN]

    class_weights = get_class_weights(y_train)

    model = CatBoostClassifier(
        iterations=300,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=42,
        verbose=0,
        class_weights=class_weights,
    )

    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= THRESHOLD).astype(int)

    accuracy = accuracy_score(y_test, y_pred)

    print("=" * 70)
    print("Model: CatBoost")
    print(f"Target: {TARGET_COLUMN}")
    print(f"Threshold: {THRESHOLD}")
    print(f"Train size: {len(train_df)}")
    print(f"Test size: {len(test_df)}")
    print(f"Number of features: {len(feature_columns)}")
    print(f"Class weights: {class_weights}")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("=" * 70)


if __name__ == "__main__":
    main()