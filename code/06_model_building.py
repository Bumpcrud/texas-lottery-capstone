"""
Model building and evaluation for the Texas Lottery capstone project.

This script:
1. Loads the cleaned County x Month x Game Category dataset.
2. Creates time-based and lagged modeling features.
3. Splits the data chronologically into training, validation, and test sets.
4. Fits baseline linear regression models.
5. Fits and tunes XGBoost regression models.
6. Evaluates performance overall and by game category.
7. Performs residual and feature-importance analysis.
"""

from pathlib import Path
from xgboost import XGBRegressor

import numpy as np
import pandas as pd
import polars as pl
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import ParameterGrid

# XGBoost will be added once the baseline pipeline is working.


# ------------------------------------------------------------
# Project paths
# ------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "output"

INPUT_FILE = OUTPUT_DIR / "county_month_game_clean.parquet"


# ------------------------------------------------------------
# Load cleaned analytical dataset
# ------------------------------------------------------------

df = (
    pl.read_parquet(INPUT_FILE)
    .sort(
        [
            "Retailer Location County",
            "Game Category",
            "Month Ending Date Parsed",
        ]
    )
)

print("Dataset shape:", df.shape)
print(df.head())

# ------------------------------------------------------------
# Create time-based and lagged features
# ------------------------------------------------------------

df = (
    df
    .with_columns(
        [
            pl.col("Month Ending Date Parsed").dt.year().alias("year"),
            pl.col("Month Ending Date Parsed").dt.month().alias("month"),
        ]
    )
    .with_columns(
        (
            pl.col("Month Ending Date Parsed").dt.year() * 12
            + pl.col("Month Ending Date Parsed").dt.month()
        ).alias("month_index")
    )
    .with_columns(
        [
            pl.col("month_index")
            .shift(1)
            .over(["Retailer Location County", "Game Category"])
            .alias("lag1_month_index"),

            pl.col("month_index")
            .shift(2)
            .over(["Retailer Location County", "Game Category"])
            .alias("lag2_month_index"),

            pl.col("month_index")
            .shift(3)
            .over(["Retailer Location County", "Game Category"])
            .alias("lag3_month_index"),

            pl.col("net_sales")
            .shift(1)
            .over(["Retailer Location County", "Game Category"])
            .alias("lag1_sales_raw"),

            pl.col("net_sales")
            .shift(2)
            .over(["Retailer Location County", "Game Category"])
            .alias("lag2_sales_raw"),

            pl.col("net_sales")
            .shift(3)
            .over(["Retailer Location County", "Game Category"])
            .alias("lag3_sales_raw"),

            pl.col("active_retailers")
            .shift(1)
            .over(["Retailer Location County", "Game Category"])
            .alias("lag1_retailers_raw"),
        ]
    )
    .with_columns(
        [
            pl.when(
                pl.col("lag1_month_index") == pl.col("month_index") - 1
            )
            .then(pl.col("lag1_sales_raw"))
            .otherwise(None)
            .alias("lag1_net_sales"),

            pl.when(
                pl.col("lag1_month_index") == pl.col("month_index") - 1
            )
            .then(pl.col("lag1_retailers_raw"))
            .otherwise(None)
            .alias("lag1_active_retailers"),

            pl.when(
                (pl.col("lag1_month_index") == pl.col("month_index") - 1)
                & (pl.col("lag2_month_index") == pl.col("month_index") - 2)
                & (pl.col("lag3_month_index") == pl.col("month_index") - 3)
            )
            .then(
                (
                    pl.col("lag1_sales_raw")
                    + pl.col("lag2_sales_raw")
                    + pl.col("lag3_sales_raw")
                )
                / 3
            )
            .otherwise(None)
            .alias("lag3_avg_net_sales"),
        ]
    )
)

print("\nLag feature preview:")
print(
    df.select(
        [
            "Retailer Location County",
            "Month Ending Date Parsed",
            "Game Category",
            "net_sales",
            "lag1_net_sales",
            "lag3_avg_net_sales",
            "active_retailers",
            "lag1_active_retailers",
        ]
    ).head(10)
)

print("\nLag availability:")
print(
    df.select(
        [
            pl.col("lag1_net_sales").is_null().sum().alias("lag1_sales_nulls"),
            pl.col("lag3_avg_net_sales").is_null().sum().alias("lag3_avg_nulls"),
            pl.col("lag1_active_retailers")
            .is_null()
            .sum()
            .alias("lag1_retailer_nulls"),
        ]
    )
)

# ------------------------------------------------------------
# Prepare modeling dataset
# ------------------------------------------------------------

model_df = (
    df
    .drop_nulls(
        [
            "lag1_net_sales",
            "lag3_avg_net_sales",
            "lag1_active_retailers",
        ]
    )
)

print("\nModeling dataset after lag requirements:")
print("Rows:", model_df.height)


# ------------------------------------------------------------
# Chronological train / validation / test split
# ------------------------------------------------------------

train_df = model_df.filter(
    pl.col("Month Ending Date Parsed") <= pl.date(2024, 8, 31)
)

validation_df = model_df.filter(
    (pl.col("Month Ending Date Parsed") >= pl.date(2024, 9, 1))
    & (pl.col("Month Ending Date Parsed") <= pl.date(2025, 8, 31))
)

test_df = model_df.filter(
    pl.col("Month Ending Date Parsed") >= pl.date(2025, 9, 1)
)


# ------------------------------------------------------------
# Validate split
# ------------------------------------------------------------

def print_split_summary(name, data):
    print(f"\n{name}")
    print(f"Rows: {data.height:,}")
    print(
        "Date range:",
        data.select(pl.col("Month Ending Date Parsed").min()).item(),
        "to",
        data.select(pl.col("Month Ending Date Parsed").max()).item(),
    )


print_split_summary("TRAIN", train_df)
print_split_summary("VALIDATION", validation_df)
print_split_summary("TEST", test_df)

print(
    "\nTotal rows across splits:",
    train_df.height + validation_df.height + test_df.height,
)

print("Modeling dataset rows:", model_df.height)

# ------------------------------------------------------------
# Define baseline features and target
# ------------------------------------------------------------

feature_columns = [
    "Retailer Location County",
    "Game Category",
    "month",
    "year",
    "lag1_net_sales",
    "lag3_avg_net_sales",
    "lag1_active_retailers",
]

target_column = "net_sales"

categorical_features = [
    "Retailer Location County",
    "Game Category",
    "month",
]

numeric_features = [
    "year",
    "lag1_net_sales",
    "lag3_avg_net_sales",
    "lag1_active_retailers",
]


# Convert Polars frames to pandas for scikit-learn
train_pd = train_df.select(feature_columns + [target_column]).to_pandas()
validation_pd = validation_df.select(feature_columns + [target_column]).to_pandas()
test_pd = test_df.select(feature_columns + [target_column]).to_pandas()


X_train = train_pd[feature_columns]
y_train = train_pd[target_column]

X_validation = validation_pd[feature_columns]
y_validation = validation_pd[target_column]

X_test = test_pd[feature_columns]
y_test = test_pd[target_column]


print("\nBaseline feature set:")
print(feature_columns)

print("\nTraining matrix shape:", X_train.shape)
print("Validation matrix shape:", X_validation.shape)
print("Test matrix shape:", X_test.shape)

# ------------------------------------------------------------
# Baseline linear regression
# ------------------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features,
        ),
        (
            "numeric",
            "passthrough",
            numeric_features,
        ),
    ]
)

linear_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression()),
    ]
)

print("\nFitting baseline linear regression...")
linear_model.fit(X_train, y_train)

validation_predictions = linear_model.predict(X_validation)

validation_mae = mean_absolute_error(
    y_validation,
    validation_predictions,
)

validation_rmse = np.sqrt(
    mean_squared_error(
        y_validation,
        validation_predictions,
    )
)

validation_r2 = r2_score(
    y_validation,
    validation_predictions,
)

print("\nBaseline Linear Regression - Validation Results")
print(f"MAE:  ${validation_mae:,.2f}")
print(f"RMSE: ${validation_rmse:,.2f}")
print(f"R²:   {validation_r2:.4f}")

# ------------------------------------------------------------
# Baseline performance by game category
# ------------------------------------------------------------

validation_results = validation_pd.copy()

validation_results["predicted_net_sales"] = validation_predictions
validation_results["residual"] = (
    validation_results["net_sales"]
    - validation_results["predicted_net_sales"]
)

validation_results["absolute_error"] = np.abs(
    validation_results["residual"]
)


category_results = []

for game_category, group in validation_results.groupby("Game Category"):

    mae = mean_absolute_error(
        group["net_sales"],
        group["predicted_net_sales"],
    )

    rmse = np.sqrt(
        mean_squared_error(
            group["net_sales"],
            group["predicted_net_sales"],
        )
    )

    r2 = r2_score(
        group["net_sales"],
        group["predicted_net_sales"],
    )

    category_results.append(
        {
            "Game Category": game_category,
            "Observations": len(group),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
        }
    )


category_results_df = pd.DataFrame(category_results)

category_results_df = category_results_df.sort_values(
    "RMSE",
    ascending=False,
)


print("\nBaseline Linear Regression - Validation by Game Category")

print(
    category_results_df.to_string(
        index=False,
        formatters={
            "MAE": lambda x: f"${x:,.2f}",
            "RMSE": lambda x: f"${x:,.2f}",
            "R2": lambda x: f"{x:.4f}",
        },
    )
)

# ------------------------------------------------------------
# Largest baseline validation errors
# ------------------------------------------------------------

largest_errors = (
    validation_results
    .sort_values("absolute_error", ascending=False)
    .head(15)
)

print("\nLargest Baseline Validation Errors")

print(
    largest_errors[
        [
            "Retailer Location County",
            "Game Category",
            "net_sales",
            "predicted_net_sales",
            "residual",
            "absolute_error",
        ]
    ].to_string(
        index=False,
        formatters={
            "net_sales": lambda x: f"${x:,.2f}",
            "predicted_net_sales": lambda x: f"${x:,.2f}",
            "residual": lambda x: f"${x:,.2f}",
            "absolute_error": lambda x: f"${x:,.2f}",
        },
    )
)

# ------------------------------------------------------------
# Scale-aware validation error by game category
# ------------------------------------------------------------

scale_results = []

for game_category, group in validation_results.groupby("Game Category"):

    mean_sales = group["net_sales"].mean()

    mae = mean_absolute_error(
        group["net_sales"],
        group["predicted_net_sales"],
    )

    normalized_mae = mae / abs(mean_sales)

    scale_results.append(
        {
            "Game Category": game_category,
            "Mean Sales": mean_sales,
            "MAE": mae,
            "Normalized MAE": normalized_mae,
        }
    )


scale_results_df = pd.DataFrame(scale_results)

scale_results_df = scale_results_df.sort_values(
    "Normalized MAE",
    ascending=False,
)


print("\nBaseline Linear Regression - Scale-Aware Error by Game Category")

print(
    scale_results_df.to_string(
        index=False,
        formatters={
            "Mean Sales": lambda x: f"${x:,.2f}",
            "MAE": lambda x: f"${x:,.2f}",
            "Normalized MAE": lambda x: f"{x:.2%}",
        },
    )
)

# ------------------------------------------------------------
# Signed-log target experiment
# ------------------------------------------------------------

def signed_log(values):
    return np.sign(values) * np.log1p(np.abs(values))


def inverse_signed_log(values):
    return np.sign(values) * np.expm1(np.abs(values))


y_train_log = signed_log(y_train)

linear_log_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", LinearRegression()),
    ]
)

print("\nFitting signed-log linear regression...")
linear_log_model.fit(X_train, y_train_log)

validation_log_predictions = linear_log_model.predict(X_validation)

# Convert predictions back to dollars
validation_log_predictions_dollars = inverse_signed_log(
    validation_log_predictions
)


log_validation_mae = mean_absolute_error(
    y_validation,
    validation_log_predictions_dollars,
)

log_validation_rmse = np.sqrt(
    mean_squared_error(
        y_validation,
        validation_log_predictions_dollars,
    )
)

log_validation_r2 = r2_score(
    y_validation,
    validation_log_predictions_dollars,
)


print("\nSigned-Log Linear Regression - Validation Results")
print(f"MAE:  ${log_validation_mae:,.2f}")
print(f"RMSE: ${log_validation_rmse:,.2f}")
print(f"R²:   {log_validation_r2:.4f}")

# ------------------------------------------------------------
# Diagnose signed-log prediction instability
# ------------------------------------------------------------

print("\nSigned-log target range in training data:")
print(f"Min: {y_train_log.min():.4f}")
print(f"Max: {y_train_log.max():.4f}")

print("\nSigned-log predictions on validation data:")
print(f"Min: {validation_log_predictions.min():.4f}")
print(f"Max: {validation_log_predictions.max():.4f}")

print("\nSigned-log prediction percentiles:")
for q in [0, 1, 5, 25, 50, 75, 95, 99, 100]:
    value = np.percentile(validation_log_predictions, q)
    print(f"{q:>3}%: {value:.4f}")

# ------------------------------------------------------------
# Create transformed predictors for signed-log experiment
# ------------------------------------------------------------

for data in [train_pd, validation_pd, test_pd]:
    data["log_lag1_net_sales"] = signed_log(
        data["lag1_net_sales"]
    )

    data["log_lag3_avg_net_sales"] = signed_log(
        data["lag3_avg_net_sales"]
    )

    data["log_lag1_active_retailers"] = np.log1p(
        data["lag1_active_retailers"]
    )

# ------------------------------------------------------------
# Signed-log model feature set
# ------------------------------------------------------------

log_feature_columns = [
    "Retailer Location County",
    "Game Category",
    "month",
    "year",
    "log_lag1_net_sales",
    "log_lag3_avg_net_sales",
    "log_lag1_active_retailers",
]

log_categorical_features = [
    "Retailer Location County",
    "Game Category",
    "month",
]

log_numeric_features = [
    "year",
    "log_lag1_net_sales",
    "log_lag3_avg_net_sales",
    "log_lag1_active_retailers",
]


X_train_log = train_pd[log_feature_columns]
X_validation_log = validation_pd[log_feature_columns]
X_test_log = test_pd[log_feature_columns]

# ------------------------------------------------------------
# Properly specified signed-log linear regression
# ------------------------------------------------------------

log_preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            log_categorical_features,
        ),
        (
            "numeric",
            "passthrough",
            log_numeric_features,
        ),
    ]
)

linear_log_model_v2 = Pipeline(
    steps=[
        ("preprocessor", log_preprocessor),
        ("model", LinearRegression()),
    ]
)

print("\nFitting signed-log linear regression with transformed predictors...")

linear_log_model_v2.fit(
    X_train_log,
    y_train_log,
)

validation_log_predictions_v2 = linear_log_model_v2.predict(
    X_validation_log
)

validation_log_predictions_dollars_v2 = inverse_signed_log(
    validation_log_predictions_v2
)


log_v2_mae = mean_absolute_error(
    y_validation,
    validation_log_predictions_dollars_v2,
)

log_v2_rmse = np.sqrt(
    mean_squared_error(
        y_validation,
        validation_log_predictions_dollars_v2,
    )
)

log_v2_r2 = r2_score(
    y_validation,
    validation_log_predictions_dollars_v2,
)


print("\nSigned-Log Linear Regression v2 - Validation Results")
print(f"MAE:  ${log_v2_mae:,.2f}")
print(f"RMSE: ${log_v2_rmse:,.2f}")
print(f"R²:   {log_v2_r2:.4f}")

print("\nTransformed prediction range:")
print(
    f"{validation_log_predictions_v2.min():.4f}"
    f" to {validation_log_predictions_v2.max():.4f}"
)

# ------------------------------------------------------------
# Initial XGBoost regression benchmark
# ------------------------------------------------------------

xgb_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            XGBRegressor(
                objective="reg:squarederror",
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                n_jobs=-1,
                tree_method="hist",
            ),
        ),
    ]
)

print("\nFitting initial XGBoost regression...")

xgb_model.fit(
    X_train,
    y_train,
)

xgb_validation_predictions = xgb_model.predict(
    X_validation
)


xgb_validation_mae = mean_absolute_error(
    y_validation,
    xgb_validation_predictions,
)

xgb_validation_rmse = np.sqrt(
    mean_squared_error(
        y_validation,
        xgb_validation_predictions,
    )
)

xgb_validation_r2 = r2_score(
    y_validation,
    xgb_validation_predictions,
)


print("\nInitial XGBoost - Validation Results")
print(f"MAE:  ${xgb_validation_mae:,.2f}")
print(f"RMSE: ${xgb_validation_rmse:,.2f}")
print(f"R²:   {xgb_validation_r2:.4f}")

# ------------------------------------------------------------
# Initial model comparison
# ------------------------------------------------------------

model_comparison_df = pd.DataFrame(
    {
        "Model": [
            "Linear Regression",
            "Signed-Log Linear Regression",
            "Initial XGBoost",
        ],
        "MAE": [
            validation_mae,
            log_v2_mae,
            xgb_validation_mae,
        ],
        "RMSE": [
            validation_rmse,
            log_v2_rmse,
            xgb_validation_rmse,
        ],
        "R2": [
            validation_r2,
            log_v2_r2,
            xgb_validation_r2,
        ],
    }
)


print("\nValidation Model Comparison")

print(
    model_comparison_df.to_string(
        index=False,
        formatters={
            "MAE": lambda x: f"${x:,.2f}",
            "RMSE": lambda x: f"${x:,.2f}",
            "R2": lambda x: f"{x:.4f}",
        },
    )
)

# ------------------------------------------------------------
# Time-based XGBoost hyperparameter tuning
# ------------------------------------------------------------

# Expanding-window folds contained entirely within the training period.
# Each validation fold occurs after its corresponding training data.

cv_folds = [
    {
        "train_end": "2022-08-31",
        "val_start": "2022-09-01",
        "val_end": "2023-02-28",
    },
    {
        "train_end": "2023-02-28",
        "val_start": "2023-03-01",
        "val_end": "2023-08-31",
    },
    {
        "train_end": "2023-08-31",
        "val_start": "2023-09-01",
        "val_end": "2024-02-29",
    },
]


param_grid = {
    "n_estimators": [300, 600],
    "max_depth": [3, 5],
    "learning_rate": [0.03, 0.07],
    "subsample": [0.8],
    "colsample_bytree": [0.8],
}


tuning_results = []

print("\nStarting time-based XGBoost tuning...")

for params in ParameterGrid(param_grid):

    fold_maes = []
    fold_rmses = []

    for fold_number, fold in enumerate(cv_folds, start=1):

        fold_train = model_df.filter(
            pl.col("Month Ending Date Parsed")
            <= pl.lit(fold["train_end"]).str.to_date()
        )

        fold_validation = model_df.filter(
            (
                pl.col("Month Ending Date Parsed")
                >= pl.lit(fold["val_start"]).str.to_date()
            )
            & (
                pl.col("Month Ending Date Parsed")
                <= pl.lit(fold["val_end"]).str.to_date()
            )
        )

        fold_train_pd = fold_train.select(
            feature_columns + [target_column]
        ).to_pandas()

        fold_validation_pd = fold_validation.select(
            feature_columns + [target_column]
        ).to_pandas()


        X_fold_train = fold_train_pd[feature_columns]
        y_fold_train = fold_train_pd[target_column]

        X_fold_validation = fold_validation_pd[feature_columns]
        y_fold_validation = fold_validation_pd[target_column]


        fold_model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    XGBRegressor(
                        objective="reg:squarederror",
                        random_state=42,
                        n_jobs=-1,
                        tree_method="hist",
                        **params,
                    ),
                ),
            ]
        )

        fold_model.fit(
            X_fold_train,
            y_fold_train,
        )

        fold_predictions = fold_model.predict(
            X_fold_validation
        )

        fold_mae = mean_absolute_error(
            y_fold_validation,
            fold_predictions,
        )

        fold_rmse = np.sqrt(
            mean_squared_error(
                y_fold_validation,
                fold_predictions,
            )
        )

        fold_maes.append(fold_mae)
        fold_rmses.append(fold_rmse)


    tuning_results.append(
        {
            **params,
            "Mean CV MAE": np.mean(fold_maes),
            "Mean CV RMSE": np.mean(fold_rmses),
        }
    )

    print(
        f"Params: {params} | "
        f"MAE: ${np.mean(fold_maes):,.2f} | "
        f"RMSE: ${np.mean(fold_rmses):,.2f}"
    )


tuning_results_df = pd.DataFrame(tuning_results)

tuning_results_df = tuning_results_df.sort_values(
    "Mean CV RMSE"
)

print("\nXGBoost Tuning Results")
print(
    tuning_results_df.to_string(
        index=False,
        formatters={
            "Mean CV MAE": lambda x: f"${x:,.2f}",
            "Mean CV RMSE": lambda x: f"${x:,.2f}",
        },
    )
)


best_params = (
    tuning_results_df
    .iloc[0][
        [
            "n_estimators",
            "max_depth",
            "learning_rate",
            "subsample",
            "colsample_bytree",
        ]
    ]
    .to_dict()
)

# Convert parameters read from pandas back to expected Python types.
best_params["n_estimators"] = int(best_params["n_estimators"])
best_params["max_depth"] = int(best_params["max_depth"])


print("\nBest XGBoost parameters:")
print(best_params)

# ------------------------------------------------------------
# Fit tuned XGBoost on full training set
# ------------------------------------------------------------

tuned_xgb_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            XGBRegressor(
                objective="reg:squarederror",
                random_state=42,
                n_jobs=-1,
                tree_method="hist",
                **best_params,
            ),
        ),
    ]
)

print("\nFitting tuned XGBoost on full training set...")

tuned_xgb_model.fit(
    X_train,
    y_train,
)

tuned_xgb_validation_predictions = tuned_xgb_model.predict(
    X_validation
)


tuned_xgb_mae = mean_absolute_error(
    y_validation,
    tuned_xgb_validation_predictions,
)

tuned_xgb_rmse = np.sqrt(
    mean_squared_error(
        y_validation,
        tuned_xgb_validation_predictions,
    )
)

tuned_xgb_r2 = r2_score(
    y_validation,
    tuned_xgb_validation_predictions,
)


print("\nTuned XGBoost - Validation Results")
print(f"MAE:  ${tuned_xgb_mae:,.2f}")
print(f"RMSE: ${tuned_xgb_rmse:,.2f}")
print(f"R²:   {tuned_xgb_r2:.4f}")

# ------------------------------------------------------------
# Final validation model comparison
# ------------------------------------------------------------

final_validation_comparison = pd.DataFrame(
    {
        "Model": [
            "Linear Regression",
            "Signed-Log Linear Regression",
            "Initial XGBoost",
            "Tuned XGBoost",
        ],
        "MAE": [
            validation_mae,
            log_v2_mae,
            xgb_validation_mae,
            tuned_xgb_mae,
        ],
        "RMSE": [
            validation_rmse,
            log_v2_rmse,
            xgb_validation_rmse,
            tuned_xgb_rmse,
        ],
        "R2": [
            validation_r2,
            log_v2_r2,
            xgb_validation_r2,
            tuned_xgb_r2,
        ],
    }
)

print("\nFinal Validation Model Comparison")

print(
    final_validation_comparison.to_string(
        index=False,
        formatters={
            "MAE": lambda x: f"${x:,.2f}",
            "RMSE": lambda x: f"${x:,.2f}",
            "R2": lambda x: f"{x:.4f}",
        },
    )
)

# ------------------------------------------------------------
# Tuned XGBoost performance by game category
# ------------------------------------------------------------

xgb_validation_results = validation_pd.copy()

xgb_validation_results["predicted_net_sales"] = (
    tuned_xgb_validation_predictions
)

xgb_validation_results["residual"] = (
    xgb_validation_results["net_sales"]
    - xgb_validation_results["predicted_net_sales"]
)

xgb_category_results = []

for game_category, group in xgb_validation_results.groupby(
    "Game Category"
):

    mae = mean_absolute_error(
        group["net_sales"],
        group["predicted_net_sales"],
    )

    rmse = np.sqrt(
        mean_squared_error(
            group["net_sales"],
            group["predicted_net_sales"],
        )
    )

    r2 = r2_score(
        group["net_sales"],
        group["predicted_net_sales"],
    )

    normalized_mae = mae / abs(group["net_sales"].mean())

    xgb_category_results.append(
        {
            "Game Category": game_category,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Normalized MAE": normalized_mae,
        }
    )


xgb_category_results_df = pd.DataFrame(
    xgb_category_results
).sort_values(
    "Normalized MAE",
    ascending=False,
)


print("\nTuned XGBoost - Validation by Game Category")

print(
    xgb_category_results_df.to_string(
        index=False,
        formatters={
            "MAE": lambda x: f"${x:,.2f}",
            "RMSE": lambda x: f"${x:,.2f}",
            "R2": lambda x: f"{x:.4f}",
            "Normalized MAE": lambda x: f"{x:.2%}",
        },
    )
)

# ------------------------------------------------------------
# Tuned XGBoost feature importance
# ------------------------------------------------------------

fitted_preprocessor = tuned_xgb_model.named_steps["preprocessor"]
fitted_xgb = tuned_xgb_model.named_steps["model"]

feature_names = fitted_preprocessor.get_feature_names_out()

importance_df = pd.DataFrame(
    {
        "Feature": feature_names,
        "Importance": fitted_xgb.feature_importances_,
    }
).sort_values(
    "Importance",
    ascending=False,
)

print("\nTop 20 XGBoost Feature Importances")
print(
    importance_df.head(20).to_string(
        index=False,
        formatters={
            "Importance": lambda x: f"{x:.4f}",
        },
    )
)

# ------------------------------------------------------------
# Aggregate XGBoost feature importance by original feature
# ------------------------------------------------------------

def feature_family(feature_name):

    if feature_name.startswith(
        "categorical__Retailer Location County_"
    ):
        return "County"

    if feature_name.startswith(
        "categorical__Game Category_"
    ):
        return "Game Category"

    if feature_name.startswith(
        "categorical__month_"
    ):
        return "Month"

    if feature_name == "numeric__lag1_net_sales":
        return "Prior Month Sales"

    if feature_name == "numeric__lag3_avg_net_sales":
        return "Prior 3-Month Avg Sales"

    if feature_name == "numeric__lag1_active_retailers":
        return "Prior Month Active Retailers"

    if feature_name == "numeric__year":
        return "Year"

    return feature_name


importance_df["Feature Family"] = (
    importance_df["Feature"].apply(feature_family)
)

importance_family_df = (
    importance_df
    .groupby("Feature Family", as_index=False)["Importance"]
    .sum()
    .sort_values("Importance", ascending=False)
)


print("\nXGBoost Feature Importance by Feature Family")

print(
    importance_family_df.to_string(
        index=False,
        formatters={
            "Importance": lambda x: f"{x:.4f}",
        },
    )
)

# ------------------------------------------------------------
# Final test evaluation
# ------------------------------------------------------------

print("\nEvaluating final models on untouched test set...")


# Linear regression
linear_test_predictions = linear_model.predict(
    X_test
)

linear_test_mae = mean_absolute_error(
    y_test,
    linear_test_predictions,
)

linear_test_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        linear_test_predictions,
    )
)

linear_test_r2 = r2_score(
    y_test,
    linear_test_predictions,
)


# Tuned XGBoost
xgb_test_predictions = tuned_xgb_model.predict(
    X_test
)

xgb_test_mae = mean_absolute_error(
    y_test,
    xgb_test_predictions,
)

xgb_test_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        xgb_test_predictions,
    )
)

xgb_test_r2 = r2_score(
    y_test,
    xgb_test_predictions,
)


print("\nFINAL TEST RESULTS")

final_test_comparison = pd.DataFrame(
    {
        "Model": [
            "Linear Regression",
            "Tuned XGBoost",
        ],
        "MAE": [
            linear_test_mae,
            xgb_test_mae,
        ],
        "RMSE": [
            linear_test_rmse,
            xgb_test_rmse,
        ],
        "R2": [
            linear_test_r2,
            xgb_test_r2,
        ],
    }
)

print(
    final_test_comparison.to_string(
        index=False,
        formatters={
            "MAE": lambda x: f"${x:,.2f}",
            "RMSE": lambda x: f"${x:,.2f}",
            "R2": lambda x: f"{x:.4f}",
        },
    )
)

# ------------------------------------------------------------
# Final linear regression performance by game category
# ------------------------------------------------------------

test_results = test_pd.copy()

test_results["predicted_net_sales"] = (
    linear_test_predictions
)

test_results["residual"] = (
    test_results["net_sales"]
    - test_results["predicted_net_sales"]
)

test_category_results = []

for game_category, group in test_results.groupby(
    "Game Category"
):

    mae = mean_absolute_error(
        group["net_sales"],
        group["predicted_net_sales"],
    )

    rmse = np.sqrt(
        mean_squared_error(
            group["net_sales"],
            group["predicted_net_sales"],
        )
    )

    r2 = r2_score(
        group["net_sales"],
        group["predicted_net_sales"],
    )

    normalized_mae = mae / abs(
        group["net_sales"].mean()
    )

    test_category_results.append(
        {
            "Game Category": game_category,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Normalized MAE": normalized_mae,
        }
    )


test_category_results_df = pd.DataFrame(
    test_category_results
).sort_values(
    "Normalized MAE",
    ascending=False,
)


print(
    "\nFinal Linear Regression "
    "- Test Performance by Game Category"
)

print(
    test_category_results_df.to_string(
        index=False,
        formatters={
            "MAE": lambda x: f"${x:,.2f}",
            "RMSE": lambda x: f"${x:,.2f}",
            "R2": lambda x: f"{x:.4f}",
            "Normalized MAE": lambda x: f"{x:.2%}",
        },
    )
)

# ------------------------------------------------------------
# Final test residual analysis with identifying information
# ------------------------------------------------------------

test_metadata = (
    test_df
    .select(
        [
            "Retailer Location County",
            "Month Ending Date Parsed",
            "Game Category",
            "net_sales",
        ]
    )
    .to_pandas()
)

test_metadata["predicted_net_sales"] = linear_test_predictions

test_metadata["residual"] = (
    test_metadata["net_sales"]
    - test_metadata["predicted_net_sales"]
)

test_metadata["absolute_error"] = np.abs(
    test_metadata["residual"]
)

largest_test_errors = (
    test_metadata
    .sort_values(
        "absolute_error",
        ascending=False,
    )
    .head(20)
)

print("\nLargest Final Test Errors - Linear Regression")

print(
    largest_test_errors.to_string(
        index=False,
        formatters={
            "net_sales": lambda x: f"${x:,.2f}",
            "predicted_net_sales": lambda x: f"${x:,.2f}",
            "residual": lambda x: f"${x:,.2f}",
            "absolute_error": lambda x: f"${x:,.2f}",
        },
    )
)

# ------------------------------------------------------------
# Actual vs predicted sales plot
# ------------------------------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    test_metadata["net_sales"],
    test_metadata["predicted_net_sales"],
    alpha=0.25,
    s=12,
)

plot_min = min(
    test_metadata["net_sales"].min(),
    test_metadata["predicted_net_sales"].min(),
)

plot_max = max(
    test_metadata["net_sales"].max(),
    test_metadata["predicted_net_sales"].max(),
)

plt.plot(
    [plot_min, plot_max],
    [plot_min, plot_max],
    linestyle="--",
)

plt.xlabel("Actual Net Sales ($)")
plt.ylabel("Predicted Net Sales ($)")
plt.title("Linear Regression: Actual vs Predicted Sales\nFinal Test Period")

plt.tight_layout()

actual_vs_predicted_path = (
    OUTPUT_DIR / "model_actual_vs_predicted.png"
)

plt.savefig(
    actual_vs_predicted_path,
    dpi=300,
)

plt.close()

print(
    "\nSaved actual vs predicted plot:",
    actual_vs_predicted_path,
)

# ------------------------------------------------------------
# Actual vs predicted sales plot - scale-adjusted view
# ------------------------------------------------------------

plt.figure(figsize=(8, 6))

plt.scatter(
    test_metadata["net_sales"],
    test_metadata["predicted_net_sales"],
    alpha=0.25,
    s=12,
)

plt.plot(
    [plot_min, plot_max],
    [plot_min, plot_max],
    linestyle="--",
)

plt.xscale("symlog", linthresh=1000)
plt.yscale("symlog", linthresh=1000)

plt.xlabel("Actual Net Sales ($)")
plt.ylabel("Predicted Net Sales ($)")
plt.title(
    "Linear Regression: Actual vs Predicted Sales\n"
    "Final Test Period, Scale-Adjusted View"
)

plt.tight_layout()

scale_plot_path = (
    OUTPUT_DIR / "model_actual_vs_predicted_symlog.png"
)

plt.savefig(
    scale_plot_path,
    dpi=300,
)

plt.close()

print(
    "\nSaved scale-adjusted actual vs predicted plot:",
    scale_plot_path,
)

# ------------------------------------------------------------
# Final test normalized MAE by game category
# ------------------------------------------------------------

plot_df = test_category_results_df.sort_values(
    "Normalized MAE",
    ascending=True,
)

plt.figure(figsize=(9, 6))

plt.barh(
    plot_df["Game Category"],
    plot_df["Normalized MAE"] * 100,
)

plt.xlabel("Normalized MAE (%)")
plt.ylabel("Game Category")
plt.title(
    "Linear Regression Error by Game Category\n"
    "Final Test Period"
)

plt.tight_layout()

category_error_path = (
    OUTPUT_DIR / "model_error_by_game_category.png"
)

plt.savefig(
    category_error_path,
    dpi=300,
)

plt.close()

print(
    "\nSaved category error plot:",
    category_error_path,
)

