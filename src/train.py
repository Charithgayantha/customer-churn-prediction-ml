
"""Baseline model training for ChurnSense AI."""

import json

import joblib
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

from src.preprocessing import (
    PROJECT_ROOT,
    RANDOM_STATE,
    load_data,
    clean_data,
    split_features_target,
    split_dataset,
    build_preprocessor
)


# ==================================================
# 1. Project configuration
# ==================================================

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODEL_DIR / "baseline_model.joblib"

METRICS_PATH = REPORT_DIR / "baseline_metrics.json"

COMPARISON_PATH = REPORT_DIR / "baseline_comparison.csv"

CV_FOLDS = 5


# ==================================================
# 2. Define baseline models
# ==================================================

def get_models():
    """Return baseline classification models."""

    return {
        "Dummy Classifier": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ),

        "Balanced Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )
    }


# ==================================================
# 3. Build model pipeline
# ==================================================

def build_model_pipeline(X, classifier):
    """Combine preprocessing and classification."""

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(X)
            ),
            (
                "classifier",
                classifier
            )
        ]
    )

    return pipeline


# ==================================================
# 4. Cross-validation
# ==================================================

def compare_models(X_train, y_train):
    """Compare models using stratified cross-validation."""

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = {
        "accuracy": "accuracy",

        "precision": make_scorer(
            precision_score,
            zero_division=0
        ),

        "recall": make_scorer(
            recall_score,
            zero_division=0
        ),

        "f1": make_scorer(
            f1_score,
            zero_division=0
        ),

        "roc_auc": "roc_auc",

        "average_precision": "average_precision"
    }

    results = []

    models = get_models()

    for name, classifier in models.items():

        print("\n" + "-" * 60)
        print(f"Evaluating: {name}")
        print("-" * 60)

        # Build complete model pipeline
        pipeline = build_model_pipeline(
            X_train,
            classifier
        )

        # Perform cross-validation
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise"
        )

        result = {
            "model": name
        }

        # Calculate mean and standard deviation
        for metric in scoring:

            result[metric] = float(
                scores[f"test_{metric}"].mean()
            )

            result[f"{metric}_std"] = float(
                scores[f"test_{metric}"].std()
            )

        # Record average training time
        result["fit_time"] = float(
            scores["fit_time"].mean()
        )

        results.append(result)

        # Display cross-validation results
        print(f"Accuracy : {result['accuracy']:.4f}")
        print(f"Precision: {result['precision']:.4f}")
        print(f"Recall   : {result['recall']:.4f}")
        print(f"F1 Score : {result['f1']:.4f}")
        print(f"ROC-AUC  : {result['roc_auc']:.4f}")

        print(
            f"Average Precision: "
            f"{result['average_precision']:.4f}"
        )

        print(
            f"Average Fit Time : "
            f"{result['fit_time']:.4f} seconds"
        )

    return pd.DataFrame(results)


# ==================================================
# 5. Select and train best baseline
# ==================================================

def train_best_model(X_train, y_train, results):
    """Select the baseline with the highest CV F1 score."""

    ranked_results = results.sort_values(
        by=["f1", "recall"],
        ascending=False
    )

    best_model_name = ranked_results.iloc[0]["model"]

    print("\n" + "-" * 60)
    print("BEST BASELINE MODEL")
    print("-" * 60)

    print("Selected model:", best_model_name)

    print(
        "Cross-validation F1:",
        round(ranked_results.iloc[0]["f1"], 4)
    )

    # Create a fresh classifier
    classifier = get_models()[best_model_name]

    # Build complete pipeline
    pipeline = build_model_pipeline(
        X_train,
        classifier
    )

    # Train using the entire training dataset
    print("\nTraining selected baseline model...")

    pipeline.fit(
        X_train,
        y_train
    )

    print("Model training completed.")

    return best_model_name, pipeline


# ==================================================
# 6. Save model and training reports
# ==================================================

def save_results(model_name, model, results):
    """Save the trained pipeline and evaluation reports."""

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save complete fitted pipeline
    joblib.dump(
        model,
        MODEL_PATH
    )

    # Create metrics report
    report = {
        "project": "ChurnSense AI",

        "selected_model": model_name,

        "selection_metric": "cross_validation_f1",

        "cv_folds": CV_FOLDS,

        "random_state": RANDOM_STATE,

        "results": results.to_dict(
            orient="records"
        ),

        "test_set_evaluated": False
    }

    # Save JSON metrics
    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    # Save CSV comparison report
    results.to_csv(
        COMPARISON_PATH,
        index=False
    )

    print("\n" + "-" * 60)
    print("SAVED ARTIFACTS")
    print("-" * 60)

    print(f"Model saved to:\n{MODEL_PATH}")

    print(f"\nMetrics saved to:\n{METRICS_PATH}")

    print(f"\nComparison saved to:\n{COMPARISON_PATH}")


# ==================================================
# 7. Main training workflow
# ==================================================

def main():

    print("=" * 60)
    print("CHURNSENSE AI - BASELINE MODEL TRAINING")
    print("=" * 60)

    # Load and clean dataset
    df = clean_data(load_data())

    print("\nDataset shape:", df.shape)

    # Separate features and target
    X, y = split_features_target(df)

    # Create training and testing datasets
    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    print("\nTraining samples:", len(X_train))

    print("Reserved test samples:", len(X_test))

    print("Input features:", X_train.shape[1])

    print("\nTraining target distribution:")

    print(y_train.value_counts())

    # Compare baseline models
    results = compare_models(
        X_train,
        y_train
    )

    # Rank models by F1 and recall
    results = results.sort_values(
        by=["f1", "recall"],
        ascending=False
    ).reset_index(drop=True)

    # Display model comparison
    display_columns = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision"
    ]

    print("\n" + "=" * 60)
    print("BASELINE MODEL COMPARISON")
    print("=" * 60)

    print(
        results[display_columns]
        .round(4)
        .to_string(index=False)
    )

    # Select and train the best baseline
    best_name, best_model = train_best_model(
        X_train,
        y_train,
        results
    )

    # Save model and reports
    save_results(
        best_name,
        best_model,
        results
    )

    # Keep test set reserved for final evaluation
    print(
        "\nIndependent test set reserved "
        "for final model evaluation."
    )

    print("\n" + "=" * 60)
    print("BASELINE TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
