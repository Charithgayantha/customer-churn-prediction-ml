
"""Hyperparameter optimization for ChurnSense AI."""

import json

import joblib
import pandas as pd

from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold
)

from sklearn.linear_model import LogisticRegression

from src.preprocessing import (
    PROJECT_ROOT,
    RANDOM_STATE,
    load_data,
    clean_data,
    split_features_target,
    split_dataset
)

from src.train import build_model_pipeline

from src.train_advanced import (
    get_advanced_models,
    get_scoring
)


# ==================================================
# 1. Configuration
# ==================================================

MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

MODEL_PATH = MODEL_DIR / "tuned_model.joblib"

METRICS_PATH = REPORT_DIR / "tuning_metrics.json"

RESULTS_PATH = REPORT_DIR / "tuning_results.csv"

CV_FOLDS = 5

N_ITER = 15


# ==================================================
# 2. Define hyperparameter search spaces
# ==================================================

def get_search_spaces():

    return {
        "Logistic Regression": {
            "classifier__C": [
                0.001, 0.01, 0.1,
                0.5, 1.0, 5.0, 10.0
            ],

            "classifier__class_weight": [
                None,
                "balanced"
            ]
        },

        "Random Forest": {
            "classifier__n_estimators": [
                100, 200, 300
            ],

            "classifier__max_depth": [
                None, 5, 10, 15, 20
            ],

            "classifier__min_samples_split": [
                2, 5, 10
            ],

            "classifier__min_samples_leaf": [
                1, 2, 4, 8
            ],

            "classifier__max_features": [
                "sqrt", "log2", 0.5
            ],

            "classifier__class_weight": [
                None,
                "balanced"
            ]
        },

        "XGBoost": {
            "classifier__n_estimators": [
                100, 200, 300
            ],

            "classifier__max_depth": [
                2, 3, 4, 5, 6
            ],

            "classifier__learning_rate": [
                0.01, 0.03, 0.05, 0.1
            ],

            "classifier__subsample": [
                0.7, 0.8, 1.0
            ],

            "classifier__colsample_bytree": [
                0.7, 0.8, 1.0
            ],

            "classifier__scale_pos_weight": [
                1.0, 2.0, 2.77, 3.0
            ],

            "classifier__reg_lambda": [
                1, 5, 10
            ]
        },

        "LightGBM": {
            "classifier__n_estimators": [
                100, 200, 300
            ],

            "classifier__learning_rate": [
                0.01, 0.03, 0.05, 0.1
            ],

            "classifier__num_leaves": [
                7, 15, 31, 63
            ],

            "classifier__max_depth": [
                3, 5, 7, -1
            ],

            "classifier__min_child_samples": [
                10, 20, 30, 50
            ],

            "classifier__class_weight": [
                None,
                "balanced"
            ],

            "classifier__reg_lambda": [
                0, 1, 5, 10
            ]
        }
    }


# ==================================================
# 3. Define models
# ==================================================

def get_tuning_models():

    models = get_advanced_models()

    models["Logistic Regression"] = (
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    )

    return models


# ==================================================
# 4. Tune individual model
# ==================================================

def tune_model(
    name,
    classifier,
    param_distributions,
    X_train,
    y_train
):

    print("\n" + "=" * 60)
    print(f"TUNING: {name}")
    print("=" * 60)

    pipeline = build_model_pipeline(
        X_train,
        classifier
    )

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Avoid requesting more combinations than exist
    n_combinations = 1

    for values in param_distributions.values():

        n_combinations *= len(values)

    search = RandomizedSearchCV(
        estimator=pipeline,

        param_distributions=param_distributions,

        n_iter=min(N_ITER, n_combinations),

        scoring=get_scoring(),

        refit="f1",

        cv=cv,

        random_state=RANDOM_STATE,

        n_jobs=1,

        verbose=1,

        error_score="raise",

        return_train_score=False
    )

    search.fit(
        X_train,
        y_train
    )

    print("\nBest parameters:")

    for parameter, value in search.best_params_.items():

        print(f"{parameter}: {value}")

    print(
        f"\nBest CV F1: "
        f"{search.best_score_:.4f}"
    )

    return search


# ==================================================
# 5. Extract tuning metrics
# ==================================================

def extract_results(name, search):

    best_index = search.best_index_

    result = {
        "model": name,
        "best_params": search.best_params_
    }

    for metric in get_scoring():

        result[metric] = float(
            search.cv_results_[
                f"mean_test_{metric}"
            ][best_index]
        )

        result[f"{metric}_std"] = float(
            search.cv_results_[
                f"std_test_{metric}"
            ][best_index]
        )

    result["fit_time"] = float(
        search.cv_results_[
            "mean_fit_time"
        ][best_index]
    )

    return result


# ==================================================
# 6. Save tuning artifacts
# ==================================================

def save_tuning_results(
    best_name,
    best_model,
    results,
    all_trials
):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        best_model,
        MODEL_PATH
    )

    results.to_csv(
        RESULTS_PATH,
        index=False
    )

    pd.concat(
        all_trials,
        ignore_index=True
    ).to_csv(
        REPORT_DIR / "tuning_trials.csv",
        index=False
    )

    report = {
        "project": "ChurnSense AI",

        "selected_model": best_name,

        "selection_metric": "cross_validation_f1",

        "search_method": "RandomizedSearchCV",

        "cv_folds": CV_FOLDS,

        "max_iterations_per_model": N_ITER,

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

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nSaved tuning artifacts:")

    print(MODEL_PATH)
    print(METRICS_PATH)
    print(RESULTS_PATH)


# ==================================================
# 7. Main workflow
# ==================================================

def main():

    print("=" * 60)
    print("CHURNSENSE AI - HYPERPARAMETER TUNING")
    print("=" * 60)

    df = clean_data(load_data())

    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = (
        split_dataset(X, y)
    )

    print("\nTraining samples:", len(X_train))

    print("Reserved test samples:", len(X_test))

    models = get_tuning_models()

    search_spaces = get_search_spaces()

    results = []

    all_trials = []

    fitted_models = {}

    for name, classifier in models.items():

        search = tune_model(
            name,
            classifier,
            search_spaces[name],
            X_train,
            y_train
        )

        result = extract_results(
            name,
            search
        )

        results.append(result)

        fitted_models[name] = (
            search.best_estimator_
        )

        trials = pd.DataFrame(
            search.cv_results_
        )

        trials.insert(
            0,
            "model",
            name
        )

        all_trials.append(trials)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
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
    print("TUNED MODEL COMPARISON")
    print("=" * 70)

    print(
        results_df[columns]
        .round(4)
        .to_string(index=False)
    )

    best_name = results_df.iloc[0]["model"]

    best_model = fitted_models[best_name]

    print("\nBest tuned model:", best_name)

    print(
        "Best CV F1:",
        round(results_df.iloc[0]["f1"], 4)
    )

    save_tuning_results(
        best_name,
        best_model,
        results_df,
        all_trials
    )

    print("\nIndependent test set remains reserved.")

    print("\n" + "=" * 60)
    print("HYPERPARAMETER TUNING COMPLETED!")
    print("=" * 60)


if __name__ == "__main__":
    main()
