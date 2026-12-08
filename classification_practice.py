"""Week 2 classification practice: Logistic Regression, Decision Tree, and KNN."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parents[1]


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Could not find dataset: {path}\n"
            "Download Kaggle Titanic train.csv, save it as "
            "data/titanic_train.csv, and see data/README.md."
        )
    df = pd.read_csv(path)
    required = {"Survived", "Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Titanic dataset is missing columns: {sorted(missing)}")
    return df


def prepare_features(df: pd.DataFrame):
    y = df["Survived"].astype(int)
    X = df.drop(columns=["Survived", "Name", "Ticket", "Cabin", "PassengerId"],
                errors="ignore").copy()

    # Add a simple family-size feature.
    if {"SibSp", "Parch"}.issubset(X.columns):
        X["FamilySize"] = X["SibSp"] + X["Parch"] + 1

    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])
    return X, y, preprocessor


def evaluate_model(name, estimator, X_train, X_test, y_train, y_test):
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor_for_model(X_train)),
        ("model", estimator),
    ])
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    print(f"{name} accuracy: {accuracy:.4f}")
    return pipeline, predictions, accuracy


def build_preprocessor_for_model(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = X.select_dtypes(exclude=["number"]).columns.tolist()
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), categorical),
    ])


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Titanic classification practice models."
    )
    parser.add_argument(
        "--input", type=Path, default=ROOT / "data" / "titanic_train.csv",
        help="Path to Kaggle Titanic train.csv",
    )
    args = parser.parse_args()
    input_path = args.input if args.input.is_absolute() else Path.cwd() / args.input
    output_dir = ROOT / "outputs"

    try:
        df = load_data(input_path)
        print("--- Titanic dataset preview ---")
        print(df.head())
        X, y, _ = prepare_features(df)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        models = {
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
        }

        results = []
        fitted = {}
        for name, estimator in models.items():
            pipeline, predictions, accuracy = evaluate_model(
                name, estimator, X_train, X_test, y_train, y_test
            )
            results.append({"Model": name, "Accuracy": accuracy})
            fitted[name] = (pipeline, predictions)

        # Confusion matrix for the Logistic Regression model.
        log_predictions = fitted["Logistic Regression"][1]
        matrix = confusion_matrix(y_test, log_predictions)
        output_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=ax)
        ax.set_title("Logistic Regression – Confusion Matrix")
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("Actual label")
        fig.tight_layout()
        fig.savefig(output_dir / "titanic_confusion_matrix.png", dpi=150)
        plt.close(fig)

        report = classification_report(
            y_test, log_predictions, zero_division=0
        )
        depth_results = []
        for depth in [1, 2, 3, 4, 5, 7, 10, None]:
            tree = Pipeline([
                ("preprocessor", build_preprocessor_for_model(X_train)),
                ("model", DecisionTreeClassifier(
                    max_depth=depth, random_state=42
                )),
            ])
            tree.fit(X_train, y_train)
            score = accuracy_score(y_test, tree.predict(X_test))
            depth_results.append({
                "max_depth": "None" if depth is None else depth,
                "accuracy": score,
            })

        pd.DataFrame(results).to_csv(
            output_dir / "classification_model_comparison.csv", index=False
        )
        pd.DataFrame(depth_results).to_csv(
            output_dir / "decision_tree_depth_comparison.csv", index=False
        )

        metrics_text = (
            "Titanic Classification Practice\n\n"
            "Model accuracy comparison:\n"
            + "\n".join(
                f"{row['Model']}: {row['Accuracy']:.4f}" for row in results
            )
            + "\n\nLogistic Regression classification report:\n"
            + report
            + "\nConfusion matrix:\n"
            + str(matrix)
            + "\n\nDecision Tree max_depth comparison:\n"
            + pd.DataFrame(depth_results).to_string(index=False)
            + "\n"
        )
        (output_dir / "classification_metrics.txt").write_text(
            metrics_text, encoding="utf-8"
        )
        print("\n--- Decision Tree max_depth comparison ---")
        print(pd.DataFrame(depth_results).to_string(index=False))
        print(f"\nOutputs saved in: {output_dir}")
        return 0

    except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
