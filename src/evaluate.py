
"""Model evaluation utilities for ChurnSense AI."""

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


# ==================================================
# 1. Calculate classification metrics
# ==================================================

def calculate_metrics(y_true, y_pred, y_prob):
    """Calculate binary classification metrics."""

    metrics = {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "f1": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(y_true, y_prob)
        ),

        "average_precision": float(
            average_precision_score(
                y_true,
                y_prob
            )
        )
    }

    return metrics


# ==================================================
# 2. Evaluate trained model
# ==================================================

def evaluate_model(model, X, y):
    """Evaluate a fitted binary classification model."""

    # Generate class predictions
    y_pred = model.predict(X)

    # Generate churn probabilities
    y_prob = model.predict_proba(X)[:, 1]

    # Calculate performance metrics
    metrics = calculate_metrics(
        y,
        y_pred,
        y_prob
    )

    # Generate confusion matrix
    metrics["confusion_matrix"] = (
        confusion_matrix(
            y,
            y_pred,
            labels=[0, 1]
        ).tolist()
    )

    # Generate classification report
    metrics["classification_report"] = (
        classification_report(
            y,
            y_pred,
            labels=[0, 1],
            target_names=[
                "No Churn",
                "Churn"
            ],
            output_dict=True,
            zero_division=0
        )
    )

    return metrics


# ==================================================
# 3. Print evaluation metrics
# ==================================================

def print_metrics(metrics):
    """Display model evaluation results."""

    print("\n" + "=" * 50)
    print("MODEL EVALUATION RESULTS")
    print("=" * 50)

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision"
    ]

    for name in metric_names:

        display_name = name.replace(
            "_", " "
        ).title()

        print(
            f"{display_name:20s}: "
            f"{metrics[name]:.4f}"
        )

    if "confusion_matrix" in metrics:

        matrix = metrics["confusion_matrix"]

        tn, fp = matrix[0]
        fn, tp = matrix[1]

        print("\nConfusion Matrix:")
        print(matrix)

        print("\nConfusion Matrix Breakdown:")
        print(f"True Negatives : {tn}")
        print(f"False Positives: {fp}")
        print(f"False Negatives: {fn}")
        print(f"True Positives : {tp}")

    print("=" * 50)
