"""
Solar PV Installation - Trend Prediction Model
================================================
Builds and evaluates trend-prediction models (Holt's Linear Trend method
and Linear Regression) on a small yearly Solar PV installation dataset.

Usage:
    python solar_trend_prediction.py --csv path/to/your_data.csv

If --csv is not given, it looks for 'solar_pv_data.csv' in the same folder.
"""

import argparse
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.holtwinters import Holt

# Split point: years <= this go to training, years after go to testing
TRAIN_END_YEAR = 2023


# ---------------------------------------------------------------------------
# 1. DATA LOADING
# ---------------------------------------------------------------------------
def load_data(csv_path: str) -> pd.DataFrame:
    """Load the CSV file and show a quick preview + structural info."""
    df = pd.read_csv(csv_path)

    print("=" * 70)
    print("STEP 1: DATA LOADING")
    print("=" * 70)
    print("\nFirst few rows:")
    print(df.head())

    print("\nDataset info:")
    df.info()

    return df


# ---------------------------------------------------------------------------
# 2. PREPROCESSING
# ---------------------------------------------------------------------------
def identify_columns(df: pd.DataFrame):
    """
    Auto-detect the year column and the target (installation) column.
    - Year column: any column whose name suggests a date/year, or whose
      values look like 4-digit years.
    - Target column: the first remaining numeric column (assumed to be
      the installation metric). If several numeric columns exist besides
      the year, the one with the highest variance is picked as target,
      since installation values usually grow/vary the most over time.
    """
    year_col = None
    for col in df.columns:
        lc = col.lower()
        if "year" in lc or "date" in lc:
            year_col = col
            break
    if year_col is None:
        # Fall back: look for a column whose values are all plausible years
        for col in df.columns:
            try:
                vals = pd.to_numeric(df[col], errors="coerce")
                if vals.between(1900, 2100).mean() > 0.9:
                    year_col = col
                    break
            except Exception:
                continue
    if year_col is None:
        raise ValueError("Could not auto-detect a year/date column in the CSV.")

    numeric_cols = [
        c for c in df.select_dtypes(include=[np.number]).columns if c != year_col
    ]
    if not numeric_cols:
        raise ValueError("Could not find a numeric installation/target column.")

    # Pick the numeric column with the highest variance as the target
    target_col = df[numeric_cols].var().idxmax()

    print(f"\nDetected year column   : '{year_col}'")
    print(f"Detected target column : '{target_col}'")
    return year_col, target_col


def preprocess_data(df: pd.DataFrame, year_col: str, target_col: str) -> pd.DataFrame:
    """Clean, convert, sort, and handle missing values."""
    print("\n" + "=" * 70)
    print("STEP 2: PREPROCESSING")
    print("=" * 70)

    df = df.copy()

    # Convert year column to a proper integer year
    df[year_col] = pd.to_datetime(df[year_col], format="%Y", errors="coerce").dt.year
    df[year_col] = df[year_col].fillna(
        pd.to_numeric(df[year_col], errors="coerce")
    )
    df[year_col] = df[year_col].astype(int)

    # Ensure target column is numeric
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")

    # Handle missing values in target: linear interpolation is the most
    # sensible choice for a time-ordered trend series (better than mean fill).
    missing_before = df[target_col].isna().sum()
    df = df.sort_values(year_col).reset_index(drop=True)
    df[target_col] = df[target_col].interpolate(method="linear")
    df[target_col] = df[target_col].bfill().ffill()  # edge cases at start/end
    missing_after = df[target_col].isna().sum()

    print(f"\nMissing values in target column before cleaning: {missing_before}")
    print(f"Missing values in target column after cleaning : {missing_after}")

    # Drop exact duplicate years, keep the first
    df = df.drop_duplicates(subset=[year_col], keep="first")

    print("\nCleaned & sorted data:")
    print(df[[year_col, target_col]])

    return df[[year_col, target_col]].rename(
        columns={year_col: "Year", target_col: "Installations"}
    )


# ---------------------------------------------------------------------------
# 3. TRAIN-TEST SPLIT
# ---------------------------------------------------------------------------
def train_test_split_by_year(df: pd.DataFrame, train_end_year: int = TRAIN_END_YEAR):
    """Split chronologically: train on years <= train_end_year, test on the rest."""
    print("\n" + "=" * 70)
    print("STEP 3: TRAIN-TEST SPLIT")
    print("=" * 70)

    train_df = df[df["Year"] <= train_end_year].reset_index(drop=True)
    test_df = df[df["Year"] > train_end_year].reset_index(drop=True)

    print(f"\nTraining set: years {train_df['Year'].min()}-{train_df['Year'].max()} "
          f"({len(train_df)} points)")
    if len(test_df):
        print(f"Testing set : years {test_df['Year'].min()}-{test_df['Year'].max()} "
              f"({len(test_df)} points)")
    else:
        print("Testing set : no data found after train_end_year!")

    if len(train_df) < 3:
        print("\nWARNING: Very few training points. Model estimates may be unstable.")

    return train_df, test_df


# ---------------------------------------------------------------------------
# 4. MODEL TRAINING
# ---------------------------------------------------------------------------
def train_linear_regression(train_df: pd.DataFrame):
    """Fit a simple Linear Regression on Year -> Installations."""
    X_train = train_df[["Year"]].values
    y_train = train_df["Installations"].values
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def train_holt_model(train_df: pd.DataFrame):
    """Fit Holt's Linear Trend (double exponential smoothing) model.
    This is generally the better choice for small, trend-only yearly series."""
    series = train_df.set_index("Year")["Installations"]
    model = Holt(series, initialization_method="estimated").fit(
        optimized=True
    )
    return model


# ---------------------------------------------------------------------------
# 5. PREDICTION
# ---------------------------------------------------------------------------
def predict_linear_regression(model, years):
    return model.predict(np.array(years).reshape(-1, 1))


def predict_holt(model, n_periods):
    return model.forecast(n_periods).values


# ---------------------------------------------------------------------------
# 6. EVALUATION
# ---------------------------------------------------------------------------
def evaluate_model(y_true, y_pred, years, model_name: str):
    """Compute MAE, MSE, RMSE, MAPE, R2 and a per-year error breakdown table."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((np.array(y_true) - np.array(y_pred)) / np.array(y_true))) * 100
    r2 = r2_score(y_true, y_pred) if len(y_true) > 1 else float("nan")

    metrics_df = pd.DataFrame(
        {
            "Metric": ["MAE", "MSE", "RMSE", "MAPE (%)", "R2 Score"],
            "Value": [mae, mse, rmse, mape, r2],
        }
    )

    print(f"\n--- Evaluation Metrics: {model_name} ---")
    print(metrics_df.to_string(index=False, float_format=lambda x: f"{x:,.4f}"))

    detail_df = pd.DataFrame(
        {
            "Year": years,
            "Actual Installation": y_true,
            "Predicted Installation": np.round(y_pred, 2),
            "Absolute Error": np.round(np.abs(np.array(y_true) - np.array(y_pred)), 2),
            "Percentage Error (%)": np.round(
                np.abs((np.array(y_true) - np.array(y_pred)) / np.array(y_true)) * 100, 2
            ),
        }
    )

    print(f"\n--- Year-wise Prediction Table: {model_name} ---")
    print(detail_df.to_string(index=False))

    return metrics_df, detail_df


# ---------------------------------------------------------------------------
# 7. VISUALIZATION
# ---------------------------------------------------------------------------
def visualize_results(train_df, test_df, lr_preds, holt_preds, output_path="trend_prediction_plot.png"):
    """Plot actual vs predicted trend for both models."""
    plt.figure(figsize=(10, 6))

    plt.plot(train_df["Year"], train_df["Installations"], "o-", color="#2c3e50",
              label="Training Data (Actual)")

    if len(test_df):
        plt.plot(test_df["Year"], test_df["Installations"], "o-", color="#27ae60",
                  label="Testing Data (Actual)")
        plt.plot(test_df["Year"], lr_preds, "s--", color="#e67e22",
                  label="Linear Regression (Predicted)")
        plt.plot(test_df["Year"], holt_preds, "^--", color="#8e44ad",
                  label="Holt's Linear Trend (Predicted)")

    plt.title("Solar PV Installation Trend: Actual vs Predicted")
    plt.xlabel("Year")
    plt.ylabel("Installations")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    print(f"\nPlot saved to: {output_path}")
    plt.close()


# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------
def main(csv_path: str):
    # 1. Load
    raw_df = load_data(csv_path)

    # 2. Identify + Preprocess
    year_col, target_col = identify_columns(raw_df)
    clean_df = preprocess_data(raw_df, year_col, target_col)

    # 3. Split
    train_df, test_df = train_test_split_by_year(clean_df, TRAIN_END_YEAR)

    if test_df.empty:
        print("\nNo testing data available after the split year. "
              "Add more recent rows to the CSV to evaluate the model.")
        return

    # 4. Train both models
    print("\n" + "=" * 70)
    print("STEP 4: MODEL TRAINING")
    print("=" * 70)
    lr_model = train_linear_regression(train_df)
    holt_model = train_holt_model(train_df)
    print("\nTrained: Linear Regression and Holt's Linear Trend models.")

    # 5. Predict on test years
    print("\n" + "=" * 70)
    print("STEP 5: PREDICTION")
    print("=" * 70)
    test_years = test_df["Year"].tolist()
    lr_preds = predict_linear_regression(lr_model, test_years)
    holt_preds = predict_holt(holt_model, n_periods=len(test_years))
    print("Predictions generated for years:", test_years)

    # 6. Evaluate both models
    print("\n" + "=" * 70)
    print("STEP 6: EVALUATION")
    print("=" * 70)
    y_true = test_df["Installations"].values
    evaluate_model(y_true, lr_preds, test_years, "Linear Regression")
    evaluate_model(y_true, holt_preds, test_years, "Holt's Linear Trend")

    # 7. Visualize
    print("\n" + "=" * 70)
    print("STEP 7: VISUALIZATION")
    print("=" * 70)
    visualize_results(train_df, test_df, lr_preds, holt_preds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Solar PV Trend Prediction")
    parser.add_argument(
        "--csv", type=str, default="solar_pv_data.csv",
        help="Path to the input CSV file"
    )
    args = parser.parse_args()

    try:
        main(args.csv)
    except FileNotFoundError:
        print(f"ERROR: File not found: {args.csv}")
        sys.exit(1)