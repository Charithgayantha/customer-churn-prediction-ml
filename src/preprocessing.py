
"""Data preprocessing utilities for ChurnSense AI."""

from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer


# ==================================================
# 1. Project configuration
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

RANDOM_STATE = 42
TEST_SIZE = 0.2


# ==================================================
# 2. Load dataset
# ==================================================

def load_data(path=DATA_PATH):
    """Load the raw customer churn dataset."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    return pd.read_csv(path)


# ==================================================
# 3. Clean dataset
# ==================================================

def clean_data(df):
    """Clean the dataset without modifying the original."""

    df = df.copy()

    # Convert TotalCharges to numerical values
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    # Handle missing charges for zero-tenure customers
    # Assumption: new customers have not accumulated charges
    df.loc[
        (df["tenure"] == 0)
        & (df["TotalCharges"].isna()),
        "TotalCharges"
    ] = 0.0

    # Remove unique customer identifier
    df = df.drop(columns=["customerID"])

    # Encode target variable
    df["Churn"] = df["Churn"].map({
        "No": 0,
        "Yes": 1
    })

    # Validate target labels
    if df["Churn"].isna().any():
        raise ValueError(
            "Unexpected or missing values in Churn column."
        )

    df["Churn"] = df["Churn"].astype(int)

    return df


# ==================================================
# 4. Separate features and target
# ==================================================

def split_features_target(df):
    """Separate input features and target variable."""

    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    return X, y


# ==================================================
# 5. Train/test split
# ==================================================

def split_dataset(X, y):
    """Create reproducible stratified train/test datasets."""

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )


# ==================================================
# 6. Build preprocessing pipeline
# ==================================================

def build_preprocessor(X):
    """Create a reusable feature preprocessing pipeline."""

    numerical_features = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    categorical_features = [
        column
        for column in X.columns
        if column not in numerical_features
    ]

    # Numerical preprocessing
    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    # Categorical preprocessing
    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    # Combine numerical and categorical pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ]
    )

    return preprocessor


# ==================================================
# 7. Test preprocessing workflow
# ==================================================

def main():

    print("=" * 60)
    print("CHURNSENSE AI - DATA PREPROCESSING")
    print("=" * 60)

    # Load raw dataset
    raw_df = load_data()

    # Investigate missing TotalCharges before cleaning
    total_charges = pd.to_numeric(
        raw_df["TotalCharges"],
        errors="coerce"
    )

    missing_charges = raw_df.loc[
        total_charges.isna(),
        [
            "tenure",
            "MonthlyCharges",
            "TotalCharges",
            "Churn"
        ]
    ]

    print("\n[1] Missing TotalCharges Before Cleaning")
    print("Missing records:", len(missing_charges))
    print(missing_charges)

    # Clean dataset
    cleaned_df = clean_data(raw_df)

    print("\n[2] Dataset Information")
    print("Original shape:", raw_df.shape)
    print("Cleaned shape:", cleaned_df.shape)

    # Missing values after cleaning
    print("\n[3] Missing Values After Cleaning")

    missing_values = cleaned_df.isnull().sum()

    if missing_values.sum() == 0:
        print("No missing values remaining.")
    else:
        print(missing_values[missing_values > 0])

    # Target distribution
    print("\n[4] Target Distribution")
    print(cleaned_df["Churn"].value_counts())

    # Separate features and target
    X, y = split_features_target(cleaned_df)

    print("\n[5] Features and Target")
    print("Features shape:", X.shape)
    print("Target shape:", y.shape)

    # Split dataset
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    print("\n[6] Train/Test Split")
    print("Training features:", X_train.shape)
    print("Testing features:", X_test.shape)
    print("Training target:", y_train.shape)
    print("Testing target:", y_test.shape)

    # Verify stratification
    print("\n[7] Training Churn Distribution")
    print(y_train.value_counts(normalize=True))

    print("\n[8] Testing Churn Distribution")
    print(y_test.value_counts(normalize=True))

    # Build preprocessing pipeline
    preprocessor = build_preprocessor(X_train)

    # Fit only on training data
    X_train_processed = preprocessor.fit_transform(X_train)

    # Transform test data using training parameters
    X_test_processed = preprocessor.transform(X_test)

    print("\n[9] Processed Dataset")
    print("Processed training shape:", X_train_processed.shape)
    print("Processed testing shape:", X_test_processed.shape)

    # Generated feature names
    feature_names = preprocessor.get_feature_names_out()

    print("\n[10] Generated Features")
    print("Total processed features:", len(feature_names))

    for feature in feature_names:
        print("-", feature)

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
