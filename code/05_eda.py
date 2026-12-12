"""
Exploratory data analysis and feature engineering for the Texas Lottery
capstone project.

This script examines the cleaned County x Month x Game Category dataset
to identify distributions, relationships, time patterns, and other
characteristics that may affect later model development.
"""

# AI assistance was used to help develop and revise the EDA approach
# and selected statistical summaries in this script.

from pathlib import Path
import polars as pl
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kruskal


# ============================================================
# 1. PROJECT PATHS AND CLEAN DATASET
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_DIR / "output"

DATA_FILE = OUTPUT_DIR / "county_month_game_clean.parquet"

df = pl.read_parquet(DATA_FILE)

print("\n=== CLEAN DATASET LOADED ===\n")
print("Rows:", df.height)
print("Columns:", df.width)
print("File loaded successfully:", DATA_FILE.exists())

print("\nSchema:")
print(df.schema)


# ============================================================
# 2. BASIC DATA QUALITY CHECK
# ============================================================

print("\n=== NULL COUNTS ===\n")

null_summary = df.null_count()
print(null_summary)

print("\nDuplicate rows:", df.is_duplicated().sum())


# ============================================================
# 3. NUMERIC DISTRIBUTION SUMMARY
# ============================================================

numeric_summary = df.select(
    pl.col("net_sales").min().alias("net_sales_min"),
    pl.col("net_sales").quantile(0.25).alias("net_sales_q1"),
    pl.col("net_sales").median().alias("net_sales_median"),
    pl.col("net_sales").mean().alias("net_sales_mean"),
    pl.col("net_sales").quantile(0.75).alias("net_sales_q3"),
    pl.col("net_sales").max().alias("net_sales_max"),
    pl.col("net_sales").std().alias("net_sales_std"),
    pl.col("net_sales").skew().alias("net_sales_skew"),

    pl.col("gross_sales").min().alias("gross_sales_min"),
    pl.col("gross_sales").median().alias("gross_sales_median"),
    pl.col("gross_sales").mean().alias("gross_sales_mean"),
    pl.col("gross_sales").max().alias("gross_sales_max"),
    pl.col("gross_sales").std().alias("gross_sales_std"),
    pl.col("gross_sales").skew().alias("gross_sales_skew"),

    pl.col("active_retailers").min().alias("retailers_min"),
    pl.col("active_retailers").median().alias("retailers_median"),
    pl.col("active_retailers").mean().alias("retailers_mean"),
    pl.col("active_retailers").max().alias("retailers_max"),
    pl.col("active_retailers").std().alias("retailers_std"),
    pl.col("active_retailers").skew().alias("retailers_skew"),
)

print("\n=== NUMERIC DISTRIBUTION SUMMARY ===\n")

for column, value in zip(
    numeric_summary.columns,
    numeric_summary.row(0),
):
    print(f"{column}: {value}")


# ============================================================
# 4. GAME CATEGORY SUMMARY
# ============================================================

game_summary = (
    df.group_by("Game Category")
    .agg(
        pl.len().alias("observations"),
        pl.col("net_sales").sum().alias("total_net_sales"),
        pl.col("net_sales").mean().alias("mean_net_sales"),
        pl.col("net_sales").median().alias("median_net_sales"),
        pl.col("net_sales").std().alias("std_net_sales"),
        pl.col("active_retailers").mean().alias("mean_active_retailers"),
        pl.col("active_retailers").median().alias("median_active_retailers"),
    )
    .sort("total_net_sales", descending=True)
)

print("\n=== GAME CATEGORY SUMMARY ===\n")
print(game_summary)

game_summary.write_csv(
    OUTPUT_DIR / "eda_game_category_summary.csv"
)


# ============================================================
# 5. BASIC CORRELATIONS
# ============================================================

correlations = df.select(
    pl.corr("net_sales", "active_retailers").alias(
        "net_sales_vs_active_retailers"
    ),
    pl.corr("net_sales", "gross_sales").alias(
        "net_sales_vs_gross_sales"
    ),
)

print("\n=== BASIC CORRELATIONS ===\n")
print(correlations)


# ============================================================
# 6. CORRELATION BY GAME CATEGORY
# ============================================================

category_correlations = (
    df.group_by("Game Category")
    .agg(
        pl.corr("net_sales", "active_retailers").alias(
            "sales_retailer_correlation"
        ),
        pl.len().alias("observations"),
    )
    .sort("sales_retailer_correlation", descending=True)
)

print("\n=== SALES VS ACTIVE RETAILERS BY GAME CATEGORY ===\n")
print(category_correlations)

category_correlations.write_csv(
    OUTPUT_DIR / "eda_category_correlations.csv"
)

# ============================================================
# 7. MONTHLY SALES AND RETAILER TRENDS
# ============================================================

monthly_trends = (
    df.group_by("Month Ending Date Parsed")
    .agg(
        pl.col("net_sales").sum().alias("total_net_sales"),
        pl.col("gross_sales").sum().alias("total_gross_sales"),
        pl.col("active_retailers").sum().alias("total_active_retailer_records"),
        pl.col("Retailer Location County").n_unique().alias("counties_reporting"),
    )
    .sort("Month Ending Date Parsed")
)

print("\n=== MONTHLY SALES TRENDS ===\n")
print(monthly_trends)

monthly_trends.write_csv(
    OUTPUT_DIR / "eda_monthly_trends.csv"
)


# ============================================================
# 8. MONTHLY SALES BY GAME CATEGORY
# ============================================================

monthly_game_trends = (
    df.group_by(
        [
            "Month Ending Date Parsed",
            "Game Category",
        ]
    )
    .agg(
        pl.col("net_sales").sum().alias("total_net_sales"),
        pl.col("active_retailers").mean().alias("mean_active_retailers"),
    )
    .sort(
        [
            "Month Ending Date Parsed",
            "Game Category",
        ]
    )
)

print("\n=== MONTHLY SALES BY GAME CATEGORY ===\n")
print(monthly_game_trends.head(30))

monthly_game_trends.write_csv(
    OUTPUT_DIR / "eda_monthly_game_trends.csv"
)

# ============================================================
# 9. SALES TRANSFORMATION CHECK
# ============================================================

df_with_log = df.with_columns(
    (
        pl.col("net_sales").sign()
        * pl.col("net_sales").abs().log1p()
    ).alias("signed_log_net_sales")
)

log_summary = df_with_log.select(
    pl.col("signed_log_net_sales").min().alias("log_min"),
    pl.col("signed_log_net_sales").median().alias("log_median"),
    pl.col("signed_log_net_sales").mean().alias("log_mean"),
    pl.col("signed_log_net_sales").max().alias("log_max"),
    pl.col("signed_log_net_sales").std().alias("log_std"),
    pl.col("signed_log_net_sales").skew().alias("log_skew"),
)

print("\n=== SIGNED LOG NET SALES SUMMARY ===\n")

for column, value in zip(
    log_summary.columns,
    log_summary.row(0),
):
    print(f"{column}: {value}")

# ============================================================
# 10. RAW NET SALES DISTRIBUTION
# ============================================================

net_sales_values = df["net_sales"].to_numpy()

plt.figure(figsize=(10, 6))
plt.hist(net_sales_values, bins=100)
plt.title("Distribution of Net Sales")
plt.xlabel("Net Sales")
plt.ylabel("Number of Observations")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "eda_net_sales_distribution.png",
    dpi=300,
)
plt.close()

# ============================================================
# 11. SIGNED LOG NET SALES DISTRIBUTION
# ============================================================

signed_log_values = df_with_log["signed_log_net_sales"].to_numpy()

plt.figure(figsize=(10, 6))
plt.hist(signed_log_values, bins=100)
plt.title("Distribution of Signed Log Net Sales")
plt.xlabel("Signed Log Net Sales")
plt.ylabel("Number of Observations")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "eda_signed_log_net_sales_distribution.png",
    dpi=300,
)
plt.close()

# ============================================================
# 12. STATEWIDE MONTHLY NET SALES TREND
# ============================================================

monthly_dates = monthly_trends["Month Ending Date Parsed"].to_list()
monthly_sales = monthly_trends["total_net_sales"].to_list()

plt.figure(figsize=(12, 6))
plt.plot(monthly_dates, monthly_sales)
plt.title("Texas Lottery Monthly Net Sales")
plt.xlabel("Month")
plt.ylabel("Total Net Sales")
plt.xticks(rotation=45)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "eda_monthly_net_sales_trend.png",
    dpi=300,
)
plt.close()

# ============================================================
# 13. TOTAL SALES BY GAME CATEGORY
# ============================================================

game_names = game_summary["Game Category"].to_list()
game_sales = game_summary["total_net_sales"].to_list()

plt.figure(figsize=(11, 6))
plt.bar(game_names, game_sales)
plt.title("Total Net Sales by Game Category")
plt.xlabel("Game Category")
plt.ylabel("Total Net Sales")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "eda_game_category_sales.png",
    dpi=300,
)
plt.close()

# ============================================================
# 14. MONTH OF YEAR SEASONAL SUMMARY
# ============================================================

seasonal_summary = (
    df.with_columns(
        pl.col("Month Ending Date Parsed").dt.month().alias("month_number")
    )
    .group_by("month_number")
    .agg(
        pl.col("net_sales").sum().alias("total_net_sales"),
        pl.col("net_sales").mean().alias("mean_net_sales"),
        pl.col("net_sales").median().alias("median_net_sales"),
        pl.len().alias("observations"),
    )
    .sort("month_number")
)

print("\n=== MONTH OF YEAR SALES SUMMARY ===\n")
print(seasonal_summary)

seasonal_summary.write_csv(
    OUTPUT_DIR / "eda_month_of_year_summary.csv"
)

# ============================================================
# 15. ANNUAL SALES SUMMARY
# ============================================================

annual_summary = (
    df.with_columns(
        pl.col("Month Ending Date Parsed").dt.year().alias("calendar_year")
    )
    .group_by("calendar_year")
    .agg(
        pl.col("net_sales").sum().alias("total_net_sales"),
        pl.col("net_sales").mean().alias("mean_net_sales"),
        pl.col("active_retailers").mean().alias("mean_active_retailers"),
        pl.len().alias("observations"),
    )
    .sort("calendar_year")
)

print("\n=== ANNUAL SALES SUMMARY ===\n")
print(annual_summary)

annual_summary.write_csv(
    OUTPUT_DIR / "eda_annual_summary.csv"
)

# ============================================================
# 16. SALES PER ACTIVE RETAILER FEATURE
# ============================================================

df_features = df.with_columns(
    (
        pl.col("net_sales") / pl.col("active_retailers")
    ).alias("sales_per_active_retailer")
)

sales_per_retailer_summary = df_features.select(
    pl.col("sales_per_active_retailer").min().alias("min"),
    pl.col("sales_per_active_retailer").median().alias("median"),
    pl.col("sales_per_active_retailer").mean().alias("mean"),
    pl.col("sales_per_active_retailer").max().alias("max"),
    pl.col("sales_per_active_retailer").std().alias("std"),
    pl.col("sales_per_active_retailer").skew().alias("skew"),
)

print("\n=== SALES PER ACTIVE RETAILER SUMMARY ===\n")

for column, value in zip(
    sales_per_retailer_summary.columns,
    sales_per_retailer_summary.row(0),
):
    print(f"{column}: {value}")

# ============================================================
# 17. MONTH OF YEAR SALES PATTERN
# ============================================================

month_numbers = seasonal_summary["month_number"].to_list()
month_means = seasonal_summary["mean_net_sales"].to_list()

plt.figure(figsize=(10, 6))
plt.bar(month_numbers, month_means)
plt.title("Average Net Sales by Month of Year")
plt.xlabel("Month")
plt.ylabel("Average Net Sales")
plt.xticks(range(1, 13))
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "eda_month_of_year_sales.png",
    dpi=300,
)
plt.close()

# ============================================================
# 18. ANNUAL MEAN NET SALES
# ============================================================

years = annual_summary["calendar_year"].to_list()
annual_means = annual_summary["mean_net_sales"].to_list()

plt.figure(figsize=(10, 6))
plt.plot(years, annual_means, marker="o")
plt.title("Average Net Sales by Calendar Year")
plt.xlabel("Calendar Year")
plt.ylabel("Average Net Sales")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "eda_annual_mean_sales.png",
    dpi=300,
)
plt.close()

# ============================================================
# 19. SALES PER ACTIVE RETAILER DISTRIBUTION
# ============================================================

sales_per_retailer_values = (
    df_features["sales_per_active_retailer"].to_numpy()
)

plt.figure(figsize=(10, 6))
plt.hist(sales_per_retailer_values, bins=100)
plt.title("Distribution of Sales per Active Retailer")
plt.xlabel("Net Sales per Active Retailer")
plt.ylabel("Number of Observations")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "eda_sales_per_active_retailer.png",
    dpi=300,
)
plt.close()

# ============================================================
# 20. SPEARMAN CORRELATION
# ============================================================

net_sales_array = df["net_sales"].to_numpy()
retailer_array = df["active_retailers"].to_numpy()

spearman_corr, spearman_p = spearmanr(
    net_sales_array,
    retailer_array,
)

print("\n=== SPEARMAN CORRELATION ===\n")
print("Net sales vs active retailers")
print(f"Spearman correlation: {spearman_corr:.4f}")
print(f"P-value: {spearman_p:.6g}")

# ============================================================
# 21. GAME CATEGORY DIFFERENCE TEST
# ============================================================

game_groups = []

for category in df["Game Category"].unique().to_list():
    values = (
        df.filter(pl.col("Game Category") == category)
        ["net_sales"]
        .to_numpy()
    )
    game_groups.append(values)

game_stat, game_p = kruskal(*game_groups)

print("\n=== KRUSKAL WALLIS TEST: GAME CATEGORY ===\n")
print(f"Test statistic: {game_stat:.4f}")
print(f"P-value: {game_p:.6g}")

# ============================================================
# 22. MONTH OF YEAR DIFFERENCE TEST
# ============================================================

df_month = df.with_columns(
    pl.col("Month Ending Date Parsed")
    .dt.month()
    .alias("month_number")
)

month_groups = []

for month in range(1, 13):
    values = (
        df_month.filter(pl.col("month_number") == month)
        ["net_sales"]
        .to_numpy()
    )
    month_groups.append(values)

month_stat, month_p = kruskal(*month_groups)

print("\n=== KRUSKAL WALLIS TEST: MONTH OF YEAR ===\n")
print(f"Test statistic: {month_stat:.4f}")
print(f"P-value: {month_p:.6g}")

# ============================================================
# 23. SALES PER RETAILER BY GAME CATEGORY
# ============================================================

sales_per_retailer_by_game = (
    df_features.group_by("Game Category")
    .agg(
        pl.col("sales_per_active_retailer")
        .mean()
        .alias("mean_sales_per_retailer"),

        pl.col("sales_per_active_retailer")
        .median()
        .alias("median_sales_per_retailer"),
    )
    .sort("median_sales_per_retailer", descending=True)
)

print("\n=== SALES PER ACTIVE RETAILER BY GAME CATEGORY ===\n")
print(sales_per_retailer_by_game)
