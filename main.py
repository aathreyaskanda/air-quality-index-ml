import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

POLLUTANTS = ["CO", "NO2", "SO2", "O3", "PM2.5", "PM10"]
RAW_FEATURES = ["CO", "NO2", "SO2", "O3", "PM2.5", "PM10", "AQI"]
ROLLING_FEATURES = ["PM2.5_3H_Avg", "PM10_3H_Avg", "NO2_3H_Avg", "O3_3H_Avg"]
TARGET_THRESHOLD = 100.0
FORECAST_HOURS = 6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an SVM to forecast hazardous AQI (> 100) six hours ahead."
    )
    parser.add_argument("--data", type=Path, default=Path("Air_Quality.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--c", type=float, default=1.0, help="SVM regularization parameter")
    parser.add_argument("--gamma", default="scale", help="RBF kernel gamma (float or 'scale')")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args()


def load_and_prepare(path: Path) -> tuple[pd.DataFrame, list[str]]:
    """Load the CSV, validate it, and construct the six-hour forecast target."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    required = {"Date", "City", *POLLUTANTS, "AQI"}
    df = pd.read_csv(path)
    missing_columns = sorted(required.difference(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")
    if df[list(required)].isna().any().any():
        raise ValueError("Dataset contains missing values in required columns")

    df["Date"] = pd.to_datetime(df["Date"], utc=True, errors="raise")
    df = df.sort_values(["City", "Date"]).reset_index(drop=True)

    if df.duplicated(["City", "Date"]).any():
        raise ValueError("Dataset contains duplicate City/Date observations")

    for pollutant in ["PM2.5", "PM10", "NO2", "O3"]:
        df[f"{pollutant}_3H_Avg"] = (
            df.groupby("City", sort=False)[pollutant]
            .transform(lambda values: values.rolling(window=3, min_periods=1).mean())
        )

    df["AQI_Future"] = df.groupby("City", sort=False)["AQI"].shift(-FORECAST_HOURS)
    df = df.dropna(subset=["AQI_Future"]).copy()
    df["Unsafe_Target"] = (df["AQI_Future"] > TARGET_THRESHOLD).astype("int8")

    feature_columns = [*RAW_FEATURES, *ROLLING_FEATURES, "City"]
    return df, feature_columns


def chronological_split(
    df: pd.DataFrame, test_size: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a per-city chronological holdout, never shuffling future observations."""
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1")

    train_parts = []
    test_parts = []
    for _, city_df in df.groupby("City", sort=False):
        city_df = city_df.sort_values("Date")
        split_at = int(len(city_df) * (1.0 - test_size))
        train_parts.append(city_df.iloc[:split_at])
        test_parts.append(city_df.iloc[split_at:])
    return pd.concat(train_parts), pd.concat(test_parts)


def build_pipeline(feature_columns: list[str], seed: int, c: float, gamma: str):
    numeric_features = [column for column in feature_columns if column != "City"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("city", OneHotEncoder(handle_unknown="ignore"), ["City"]),
        ]
    )
    smote = SMOTE(random_state=seed)
    svm = SVC(
        kernel="rbf",
        C=c,
        gamma=gamma,
        class_weight="balanced",
        probability=True,
        random_state=seed,
    )
    return ImbPipeline(
        [("preprocessor", preprocessor), ("smote", smote), ("model", svm)]
    )


def save_plots(df: pd.DataFrame, pipeline, X_test, y_test, output_dir: Path) -> None:
    y_pred = pipeline.predict(X_test)

    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["Safe", "Unsafe"],
        cmap="Blues",
        ax=ax,
    )
    ax.set_title("SVM Early Warning Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    numeric = df[["AQI", "PM2.5", "NO2", "PM10"]].copy()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, column in zip(axes.ravel(), numeric.columns):
        ax.hist(numeric[column], bins=50, color="#4C78A8", edgecolor="white")
        ax.set_title(column)
        ax.set_xlabel(column)
        ax.set_ylabel("Frequency")
    fig.suptitle("Air Quality Dataset Distribution")
    fig.tight_layout()
    fig.savefig(output_dir / "feature_distributions.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    df, feature_columns = load_and_prepare(args.data)
    train_df, test_df = chronological_split(df, args.test_size)

    X_train = train_df[feature_columns]
    y_train = train_df["Unsafe_Target"]
    X_test = test_df[feature_columns]
    y_test = test_df["Unsafe_Target"]

    if args.gamma != "scale":
        try:
            args.gamma = float(args.gamma)
        except ValueError as exc:
            raise ValueError("--gamma must be 'scale' or a numeric value") from exc

    pipeline = build_pipeline(feature_columns, args.seed, args.c, args.gamma)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_probability = pipeline.predict_proba(X_test)[:, 1]

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_probability)
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=["Safe", "Unsafe"], zero_division=0))
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"Unsafe observations in test set: {int(y_test.sum())}")

    joblib.dump(pipeline, output_dir / "svm_early_warning.joblib")
    metadata = {
        "data": str(args.data.resolve()),
        "forecast_hours": FORECAST_HOURS,
        "unsafe_threshold_aqi": TARGET_THRESHOLD,
        "features": feature_columns,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_class_counts": y_train.value_counts().sort_index().to_dict(),
        "test_class_counts": y_test.value_counts().sort_index().to_dict(),
        "roc_auc": float(roc_auc),
        "classification_report": report,
    }
    (output_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2))

    if not args.no_plots:
        sns.set_theme(style="whitegrid")
        save_plots(df, pipeline, X_test, y_test, output_dir)

    print(f"Saved model and artifacts to: {output_dir}")


if __name__ == "__main__":
    main()
