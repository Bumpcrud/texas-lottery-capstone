
# Modeling Geographic and Temporal Patterns in Texas Lottery Sales

**Author:** Christopher Gilbert  
**University:** University of Wisconsin - Green Bay  
**Program:** Master of Science in Data Science  
**Course:** DS 785 Capstone Project  
**Completed:** December 2026

## Project Overview

This repository contains the Python code used throughout my Master of Science in Data Science capstone project. The project examined geographic and temporal patterns in Texas Lottery sales and evaluated the potential of predictive modeling to support forecasting, performance monitoring, and business decision making.

Multiple linear regression and XGBoost regression were developed and evaluated to estimate monthly net sales at the County x Month x Game Category level.

## Data Source

The project used the Texas Lottery Sales by Fiscal Month/Year, Game and Retailer dataset from the Texas Open Data Portal.

https://data.texas.gov/d/beka-uwfq

The source dataset contained approximately 51.9 million records across 30 variables, covering September 2020 through August 2026. The original CSV was approximately 16.13 GB and is not included in this repository due to its size.

Following aggregation, cleaning, and validation, the analytical dataset contained 161,114 observations. Feature engineering and historical lag requirements reduced the final modeling dataset to 153,741 observations.

## Code Organization

The Python scripts are located in the `code` directory and are organized according to the stages of the project.

### 01_profile_data.py

Profiles the raw dataset, converts date and financial fields, creates summary outputs, and aggregates the source data to County x Month x Game Category.

### 02_validate_aggregation.py

Evaluates aggregation coverage, small retailer groups, county labels, and unusual negative net sales observations.

### 03_prepare_analytical_data.py

Removes records without usable county geography, validates analytical keys, and creates the cleaned dataset used for exploratory analysis and modeling.

### 04_investigate_negative_sales.py

Reviews negative net sales observations using the original ticket adjustment, cancellation, and return fields.

### 05_eda.py

Performs exploratory data analysis, including descriptive statistics, distribution analysis, correlation analysis, statistical testing, temporal analysis, and visualization.

### 06_model_building.py

Creates time based and lagged predictors, establishes chronological training, validation, and test partitions, develops linear regression and XGBoost models, evaluates target transformations, performs hyperparameter optimization, and examines model performance, residuals, and feature importance.

## Software and Libraries

- Python 3.12
- Polars
- Pandas
- NumPy
- SciPy
- Matplotlib
- Scikit-learn
- XGBoost
- PyArrow

## Local Project Structure

The scripts were developed and executed using the following local directory structure:

    Lottery_Project/
        code/
        data/
        output/
        notes/

The `data` directory contained the original source dataset. The `output` directory contained intermediate analytical datasets, statistical summaries, model results, and visualizations.

These directories and their contents are not included in the public repository. To reproduce the analysis locally, create the required directories and obtain the corresponding source dataset.

## Execution Order

The scripts are numbered according to the analytical workflow and should be executed in numerical order from 01 through 06.

The negative sales investigation in Script 04 provides supporting validation and does not modify the cleaned analytical dataset.

## Final Model Performance

Multiple linear regression was selected as the final model based on validation performance. Results from the separate test period of September 2025 through August 2026 are presented below.

| Model | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Linear Regression | $31,281 | $229,376 | 0.9903 |
| Tuned XGBoost | $44,188 | $363,308 | 0.9756 |

Although linear regression demonstrated strong aggregate predictive performance, forecasting reliability varied considerably across game categories.

The project demonstrated the potential of predictive modeling to support expected sales estimates, residual monitoring, and further investigation of unusual sales behavior.

## AI Use

Documentation regarding the use of generative AI is available in [AI_USE.md](AI_USE.md). Additional acknowledgments are included within the relevant Python scripts.

