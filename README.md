# ChurnSense AI — Customer Churn Prediction

ChurnSense AI is an in-progress machine-learning project that explores customer churn in the IBM Telco Customer Churn dataset. The initial milestone establishes a reproducible repository and an exploratory data analysis (EDA); model training and application features are planned, not implemented.

## Business problem and objectives

Customer churn reduces recurring revenue and can increase customer acquisition costs. This project aims to:

- Understand customer and service characteristics associated with churn.
- Build and evaluate a reliable churn prediction model in a later milestone.
- Present useful, explainable insights to support customer-retention decisions.

Predictions should inform—not replace—customer-service judgment and should be evaluated for performance and fairness before operational use.

## Technology stack

- Python, pandas, NumPy
- Jupyter Notebook for exploration
- Matplotlib and Seaborn for visualization
- Planned: scikit-learn, XGBoost, SHAP, FastAPI, and Streamlit

Installed package versions are listed in `requirements.txt`.

## Dataset

This project uses the [IBM Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn), distributed through Kaggle. Download the dataset from the Kaggle page and place the CSV at:

```text
data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv
```

The raw dataset is excluded from Git. Follow Kaggle's current download and license/usage terms; the repository does not redistribute the dataset. Automated download is not configured.

## Repository structure

```text
data/          Local raw and processed data (not committed)
notebooks/     EDA and future model experiments
src/           Future preprocessing, training, evaluation, and prediction code
models/        Future generated model artifacts (not committed)
api/           Future prediction API
app/           Future dashboard
tests/         Automated tests
reports/       Future analysis reports
```

## Environment setup and notebook

Use Python 3.10 or newer. From the repository root, create and activate a virtual environment, then install the listed dependencies:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

Open `notebooks/01_eda.ipynb` in Jupyter or VS Code and run its cells from top to bottom. The notebook resolves the dataset relative to the repository; it reports a helpful error if the CSV has not been downloaded. `notebooks/02_model_experiments.ipynb` is reserved for a future milestone.

## Verified initial EDA

The initial EDA was run against the local IBM Telco CSV (which remains excluded from Git):

- **Shape:** 7,043 customers and 21 columns.
- **Missing and duplicate records:** No parsed missing cells and no exact duplicate rows. A raw-field check found 11 blank `TotalCharges` values; there were no nonblank values that failed numeric parsing. Because `TotalCharges` is loaded as text in the source dataframe, those blanks are not counted as parsed missing values.
- **Feature types:** 3 numeric columns (`SeniorCitizen`, `tenure`, `MonthlyCharges`) and 18 non-numeric/categorical columns, including `TotalCharges` as stored in the CSV.
- **Churn:** 5,174 customers (73.46%) did not churn and 1,869 (26.54%) did. The majority-to-minority ratio is 2.77:1, so the target classes are imbalanced.
- **Initial data-quality note:** `customerID` is unique for all 7,043 rows. The blank `TotalCharges` values warrant explicit handling during a future preprocessing step; no cleaning or modeling was performed in this EDA.

These are descriptive results only and do not establish causal relationships or predictive performance.

## Development status

**Current:** Initial project structure and EDA are complete. The raw dataset is local-only and is not included in the repository. No model, API, dashboard, or container configuration has been implemented.

## Planned features

1. Add leakage-aware preprocessing and compare baseline classification models.
2. Evaluate recall, precision, ROC-AUC, calibration, and subgroup performance.
3. Add explainability, a prediction API, and an interactive dashboard.
4. Add tests, reproducible deployment, and containerization.
