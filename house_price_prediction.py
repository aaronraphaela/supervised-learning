"""Week 2 Mini Project 2: House Price Prediction using Linear Regression."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find dataset: {path}\n"
            "Download Kaggle House Prices train.csv, save it as "
            "data/house_train.csv, and see data/README.md."
        )
    df = pd.read_csv(path)
    if "SalePrice" not in df.columns:
        raise ValueError("Expected target column 'SalePrice' was not found.")
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_columns = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a Linear Regression house-price model."
    )
    parser.add_argument(
        "--input", type=Path, default=ROOT / "data" / "house_train.csv",
        help="Path to Kaggle House Prices train.csv",
    )
    args = parser.parse_args()
    input_path = args.input if args.input.is_absolute() else Path.cwd() / args.input
    output_dir = ROOT / "outputs"

    try:
        df = load_data(input_path)
        print("--- Dataset preview ---")
        print(df.head())
        print("\n--- Dataset shape ---")
        print(df.shape)
        print("\n--- Missing values (top 15) ---")
        print(df.isnull().sum().sort_values(ascending=False).head(15))

        y = df["SalePrice"]
        # Id is an identifier, not a meaningful house characteristic.
        X = df.drop(columns=["SalePrice", "Id"], errors="ignore")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = Pipeline([
            ("preprocessor", build_preprocessor(X_train)),
            ("regressor", LinearRegression()),
        ])
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        r2 = r2_score(y_test, predictions)
        mse = mean_squared_error(y_test, predictions)
        rmse = float(np.sqrt(mse))

        output_dir.mkdir(parents=True, exist_ok=True)
        prediction_frame = pd.DataFrame({
            "ActualSalePrice": y_test.to_numpy(),
            "PredictedSalePrice": predictions,
        })
        prediction_frame.to_csv(
            output_dir / "house_price_predictions.csv", index=False
        )

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.scatter(y_test, predictions, alpha=0.65)
        lower = min(float(y_test.min()), float(predictions.min()))
        upper = max(float(y_test.max()), float(predictions.max()))
        ax.plot([lower, upper], [lower, upper], linestyle="--")
        ax.set_title("Actual vs Predicted House Prices")
        ax.set_xlabel("Actual Sale Price")
        ax.set_ylabel("Predicted Sale Price")
        fig.tight_layout()
        fig.savefig(
            output_dir / "house_price_actual_vs_predicted.png", dpi=150
        )
        plt.close(fig)

        metrics = (
            "Linear Regression – House Price Prediction\n"
            f"R2 score: {r2:.4f}\n"
            f"Mean Squared Error (MSE): {mse:.2f}\n"
            f"Root Mean Squared Error (RMSE): {rmse:.2f}\n"
            f"Training rows: {len(X_train)}\n"
            f"Testing rows: {len(X_test)}\n"
        )
        (output_dir / "house_price_metrics.txt").write_text(
            metrics, encoding="utf-8"
        )
        print("\n--- Evaluation ---")
        print(metrics)
        print(f"Outputs saved in: {output_dir}")
        return 0

    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
