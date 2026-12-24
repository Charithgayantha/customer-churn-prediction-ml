
"""Advanced model training for ChurnSense AI."""

import json

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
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

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.preprocessing import (
    PROJECT_ROOT,
    RANDOM_STATE,
    load_data,
    clean_data,
    split_features_target,
    split_dataset
)

from src.train import build_model_pipeline


# ==================================================
# 1. Configuration
# ==================================================

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODEL_DIR / "advanced_model.joblib"

METRICS_PATH = REPORT_DIR / "advanced_metrics.json"

COMPARISON_PATH = REPORT_DIR / "advanced_comparison.csv"

CV_FOLDS = 5


# ==================================================
# 2. Define advanced models
# ==================================================

def get_advanced_models():
    """Return advanced classification models."""

    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=1
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            verbosity=-1,
            n_jobs=1
        )
    }


# ==================================================
# 3. Cross-validation scoring
# ==================================================

def get_scoring():

    return {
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


# ==================================================
# 4. Compare advanced models
# ==================================================

def compare_advanced_models(X_train, y_train):
    """Evaluate advanced models using cross-validation."""

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    scoring = get_scoring()

    results = []

    for name, classifier in get_advanced_models().items():

        print("\n" + "-" * 60)
        print(f"Evaluating: {name}")
        print("-" * 60)

        pipeline = build_model_pipeline(
            X_train,
            classifier
        )

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise"
        )

        result = {"model": name}

        for metric in scoring:

            result[metric] = float(
                scores[f"test_{metric}"].mean()
            )

            result[f"{metric}_std"] = float(
                scores[f"test_{metric}"].std()
            )

        result["fit_time"] = float(
            scores["fit_time"].mean()
        )

        results.append(result)

        for metric in scoring:

            print(
                f"{metric.title():20s}: "
                f"{result[metric]:.4f}"
            )

        print(
            f"Average fit time: "
            f"{result['fit_time']:.4f} seconds"
        )

    return pd.DataFrame(results)


# ==================================================
# 5. Train best advanced model
# ==================================================

def train_best_advanced_model(
    X_train,
    y_train,
    results
):
    """Train the advanced model with highest CV F1."""

    ranked_results = results.sort_values(
        by=["f1", "recall"],
        ascending=False
    )

    best_name = ranked_results.iloc[0]["model"]

    classifier = get_advanced_models()[best_name]

    pipeline = build_model_pipeline(
        X_train,
        classifier
    )

    print("\nSelected advanced model:", best_name)

    print("Training selected model...")

    pipeline.fit(X_train, y_train)

    return best_name, pipeline


# ==================================================
# 6. Save artifacts
# ==================================================

def save_results(model_name, model, results):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, MODEL_PATH)

    results.to_csv(
        COMPARISON_PATH,
        index=False
    )

    report = {
        "project": "ChurnSense AI",
        "selected_model": model_name,
        "selection_metric": "cross_validation_f1",
        "cv_folds": CV_FOLDS,
        "random_state": RANDOM_STATE,
        "test_set_evaluated": False,
        "results": results.to_dict(
            orient="records"
        )
    }

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("\nSaved artifacts:")

    print(MODEL_PATH)
    print(METRICS_PATH)
    print(COMPARISON_PATH)


# ==================================================
# 7. Compare with baseline models
# ==================================================

def compare_with_baseline(advanced_results):

    baseline_path = (
        REPORT_DIR / "baseline_comparison.csv"
    )

    if baseline_path.exists():

        baseline_results = pd.read_csv(
            baseline_path
        )

        combined = pd.concat(
            [
                baseline_results,
                advanced_results
            ],
            ignore_index=True
        )

    else:

        print(
            "\nBaseline report not found. "
            "Displaying advanced models only."
        )

        combined = advanced_results.copy()

    combined = combined.sort_values(
        by=["f1", "recall"],
        ascending=False
    ).reset_index(drop=True)

    columns = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision"
    ]

    print("\n" + "=" * 70)
    print("OVERALL MODEL COMPARISON")
    print("=" * 70)

    print(
        combined[columns]
        .round(4)
        .to_string(index=False)
    )

    combined.to_csv(
        REPORT_DIR / "overall_comparison.csv",
        index=False
    )

    print(
        "\nHighest CV F1 model:",
        combined.iloc[0]["model"]
    )


# ==================================================
# 8. Main workflow
# ==================================================

def main():

    print("=" * 60)
    print("CHURNSENSE AI - ADVANCED MODEL TRAINING")
    print("=" * 60)

    df = clean_data(load_data())

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    print("\nTraining samples:", len(X_train))

    print("Reserved test samples:", len(X_test))

    results = compare_advanced_models(
        X_train,
        y_train
    )

    results = results.sort_values(
        by=["f1", "recall"],
        ascending=False
    ).reset_index(drop=True)

    best_name, best_model = (
        train_best_advanced_model(
            X_train,
            y_train,
            results
        )
    )

    save_results(
        best_name,
        best_model,
        results
    )

    compare_with_baseline(results)

    print("\nIndependent test set remains reserved.")

    print("\n" + "=" * 60)
    print("ADVANCED TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
