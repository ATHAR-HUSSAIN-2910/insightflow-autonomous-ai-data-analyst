
import pandas as pd
import traceback
from pathlib import Path
from pprint import pprint

from tools.statistics import calculate_descriptive_statistics
from tools.correlation import analyse_correlations
from tools.trends import analyse_trends
from tools.categorical_analysis import analyse_categories
from tools.outlier_detection import detect_outliers
from tools.visualization import create_chart


# ======================================================
# 1. IDENTIFIER COLUMN DETECTION
# ======================================================

def is_identifier_column(column: str) -> bool:

    name = str(column).strip().lower()

    identifier_names = {
        "id",
        "identifier",
        "uuid",
        "index",
        "serial_number",
        "transaction_number",
        "order_number",
        "customer_number"
    }

    if name in identifier_names:
        return True

    if name.endswith("_id"):
        return True

    if name.startswith("id_"):
        return True

    if name.endswith("_identifier"):
        return True

    return False


# ======================================================
# 2. SELECT NUMERICAL COLUMNS FOR CHARTS
# ======================================================

def get_chart_numerical_columns(
    df: pd.DataFrame
) -> list:

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    return [
        column
        for column in numerical_columns
        if not is_identifier_column(column)
    ]


# ======================================================
# 3. SELECT CATEGORICAL COLUMNS FOR CHARTS
# ======================================================

def get_chart_categorical_columns(
    df: pd.DataFrame
) -> list:

    categorical_columns = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    selected_columns = []

    max_categories = min(
        30,
        max(10, int(len(df) * 0.20))
    )

    for column in categorical_columns:

        if is_identifier_column(column):
            continue

        unique_count = df[column].nunique(
            dropna=True
        )

        if unique_count < 2:
            continue

        if unique_count > max_categories:
            continue

        selected_columns.append(column)

    return selected_columns


# ======================================================
# 4. SELECT PREFERRED COLUMNS
# ======================================================

def select_preferred_column(
    columns: list,
    preferred_keywords: list
):

    for keyword in preferred_keywords:

        for column in columns:

            if keyword in column.lower():
                return column

    return columns[0] if columns else None


# ======================================================
# 5. DETECT DATE COLUMN
# ======================================================

def detect_date_column(
    df: pd.DataFrame
):

    date_keywords = [
        "date",
        "datetime",
        "timestamp"
    ]

    for column in df.columns:

        column_name = str(column).lower()

        if any(
            keyword in column_name
            for keyword in date_keywords
        ):

            parsed_dates = pd.to_datetime(
                df[column],
                errors="coerce"
            )

            if parsed_dates.notna().sum() >= 2:
                return column

    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        parsed_dates = pd.to_datetime(
            df[column],
            errors="coerce"
        )

        valid_count = parsed_dates.notna().sum()

        if len(df) > 0:

            valid_ratio = valid_count / len(df)

            if valid_ratio >= 0.80:
                return column

    return None


# ======================================================
# 6. DETERMINE TREND AGGREGATION METHOD
# ======================================================

def get_trend_aggregation(
    column: str
) -> str:

    column_name = column.lower()

    sum_keywords = [
        "sales",
        "revenue",
        "quantity",
        "units",
        "orders",
        "transactions",
        "profit",
        "cost",
        "expenses",
        "amount"
    ]

    mean_keywords = [
        "price",
        "rating",
        "discount",
        "percentage",
        "percent",
        "rate",
        "score",
        "temperature",
        "duration",
        "age"
    ]

    if any(
        keyword in column_name
        for keyword in sum_keywords
    ):
        return "sum"

    if any(
        keyword in column_name
        for keyword in mean_keywords
    ):
        return "mean"

    return "mean"


# ======================================================
# 7. RUN EDA AGENT
# ======================================================

def run_eda_agent(
    df: pd.DataFrame
) -> dict:

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    if df.empty:
        raise ValueError(
            "Dataset is empty."
        )

    errors = []
    error_details = {}

    results = {
        "agent": "EDA Agent",
        "status": "success",
        "descriptive_statistics": {},
        "correlations": {},
        "categorical_analysis": {},
        "outlier_analysis": {},
        "trend_analysis": {},
        "charts": {},
        "chart_selections": {},
        "errors": [],
        "error_details": {},
        "failed_sections": [],
        "section_status": {}
    }

    def record_failure(section, error):

        message = str(error)
        full_traceback = traceback.format_exc()

        errors.append(
            f"{section} failed: {message}"
        )

        error_details[section] = {
            "error": message,
            "traceback": full_traceback
        }

        results["section_status"][section] = "failed"

    # --------------------------------------------------
    # A. DESCRIPTIVE STATISTICS
    # --------------------------------------------------

    try:

        results["descriptive_statistics"] = (
            calculate_descriptive_statistics(df)
        )

        results["section_status"][
            "descriptive_statistics"
        ] = "success"

    except Exception as error:

        record_failure(
            "descriptive_statistics",
            error
        )

    # --------------------------------------------------
    # B. CORRELATION ANALYSIS
    # --------------------------------------------------

    try:

        results["correlations"] = (
            analyse_correlations(df)
        )

        results["section_status"][
            "correlations"
        ] = "success"

    except Exception as error:

        record_failure(
            "correlations",
            error
        )

    # --------------------------------------------------
    # C. CATEGORICAL ANALYSIS
    # --------------------------------------------------

    try:

        results["categorical_analysis"] = (
            analyse_categories(df)
        )

        results["section_status"][
            "categorical_analysis"
        ] = "success"

    except Exception as error:

        record_failure(
            "categorical_analysis",
            error
        )

    # --------------------------------------------------
    # D. OUTLIER ANALYSIS
    # --------------------------------------------------

    try:

        results["outlier_analysis"] = (
            detect_outliers(df)
        )

        results["section_status"][
            "outlier_analysis"
        ] = "success"

    except Exception as error:

        record_failure(
            "outlier_analysis",
            error
        )

    # --------------------------------------------------
    # E. TREND ANALYSIS
    # --------------------------------------------------

    try:

        date_column = detect_date_column(df)

        numerical_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

        if date_column and numerical_columns:

            aggregation_methods = {
                column: get_trend_aggregation(column)
                for column in numerical_columns
            }

            results["trend_analysis"] = analyse_trends(
                df=df,
                date_column=date_column,
                value_columns=numerical_columns,
                frequency="ME",
                aggregation=aggregation_methods
            )

            trend_result = results["trend_analysis"]

            if (
                isinstance(trend_result, dict)
                and trend_result.get("status") in [
                    "failed",
                    "error"
                ]
            ):

                message = trend_result.get(
                    "message",
                    "Trend analysis returned a failure status."
                )

                errors.append(
                    f"trend_analysis failed: {message}"
                )

                error_details["trend_analysis"] = {
                    "error": message,
                    "traceback": None
                }

                results["section_status"][
                    "trend_analysis"
                ] = "failed"

            else:

                results["section_status"][
                    "trend_analysis"
                ] = "success"

        else:

            results["trend_analysis"] = {
                "status": "insufficient_data",
                "message": (
                    "No suitable date column or numerical "
                    "columns were found for trend analysis."
                )
            }

            results["section_status"][
                "trend_analysis"
            ] = "skipped"

    except Exception as error:

        record_failure(
            "trend_analysis",
            error
        )

    # --------------------------------------------------
    # F. CHART COLUMN SELECTION
    # --------------------------------------------------

    chart_numerical_columns = []
    chart_categorical_columns = []

    selected_metric = None
    selected_category = None

    try:

        chart_numerical_columns = (
            get_chart_numerical_columns(df)
        )

        chart_categorical_columns = (
            get_chart_categorical_columns(df)
        )

        preferred_metrics = [
            "sales",
            "revenue",
            "profit",
            "amount",
            "quantity",
            "units",
            "price",
            "cost"
        ]

        preferred_categories = [
            "category",
            "city",
            "region",
            "segment",
            "department",
            "product",
            "payment_method"
        ]

        selected_metric = select_preferred_column(
            chart_numerical_columns,
            preferred_metrics
        )

        selected_category = select_preferred_column(
            chart_categorical_columns,
            preferred_categories
        )

        results["chart_selections"] = {
            "numerical_columns": chart_numerical_columns,
            "categorical_columns": chart_categorical_columns,
            "selected_metric": selected_metric,
            "selected_category": selected_category
        }

        results["section_status"][
            "chart_selection"
        ] = "success"

    except Exception as error:

        record_failure(
            "chart_selection",
            error
        )

    # --------------------------------------------------
    # G. HISTOGRAM
    # --------------------------------------------------

    if selected_metric:

        try:

            chart = create_chart(
                df=df,
                chart_type="histogram",
                x_column=selected_metric,
                title=f"Distribution of {selected_metric}"
            )

            if chart is None:
                raise ValueError(
                    "Histogram generation returned no chart."
                )

            results["charts"]["histogram"] = chart

            results["section_status"][
                "histogram"
            ] = "success"

        except Exception as error:

            record_failure(
                "histogram",
                error
            )

    else:

        results["section_status"][
            "histogram"
        ] = "skipped"

    # --------------------------------------------------
    # H. BAR CHART
    # --------------------------------------------------

    if selected_category and selected_metric:

        try:

            chart = create_chart(
                df=df,
                chart_type="bar",
                x_column=selected_category,
                y_column=selected_metric,
                title=(
                    f"{selected_metric} by "
                    f"{selected_category}"
                ),
                aggregation="sum"
            )

            if chart is None:
                raise ValueError(
                    "Bar chart generation returned no chart."
                )

            results["charts"]["bar"] = chart

            results["section_status"][
                "bar"
            ] = "success"

        except Exception as error:

            record_failure(
                "bar_chart",
                error
            )

    else:

        results["section_status"][
            "bar"
        ] = "skipped"

    # --------------------------------------------------
    # I. SCATTER PLOT
    # --------------------------------------------------

    scatter_x = None
    scatter_y = None

    if selected_metric:

        if (
            "quantity" in chart_numerical_columns
            and selected_metric != "quantity"
        ):

            scatter_x = "quantity"
            scatter_y = selected_metric

        elif len(chart_numerical_columns) >= 2:

            scatter_x = chart_numerical_columns[0]
            scatter_y = chart_numerical_columns[1]

    if scatter_x and scatter_y:

        try:

            chart = create_chart(
                df=df,
                chart_type="scatter",
                x_column=scatter_x,
                y_column=scatter_y,
                title=f"{scatter_y} vs {scatter_x}"
            )

            if chart is None:
                raise ValueError(
                    "Scatter chart generation returned no chart."
                )

            results["charts"]["scatter"] = chart

            results["section_status"][
                "scatter"
            ] = "success"

        except Exception as error:

            record_failure(
                "scatter_chart",
                error
            )

    else:

        results["section_status"][
            "scatter"
        ] = "skipped"

    # --------------------------------------------------
    # J. CORRELATION HEATMAP
    # --------------------------------------------------

    if len(chart_numerical_columns) >= 2:

        try:

            heatmap_df = df[
                chart_numerical_columns
            ]

            chart = create_chart(
                df=heatmap_df,
                chart_type="heatmap",
                title="Numerical Feature Correlation Heatmap"
            )

            if chart is None:
                raise ValueError(
                    "Heatmap generation returned no chart."
                )

            results["charts"]["heatmap"] = chart

            results["section_status"][
                "heatmap"
            ] = "success"

        except Exception as error:

            record_failure(
                "heatmap",
                error
            )

    else:

        results["section_status"][
            "heatmap"
        ] = "skipped"

    # --------------------------------------------------
    # K. FINAL STATUS
    # --------------------------------------------------

    results["errors"] = errors
    results["error_details"] = error_details

    results["failed_sections"] = [
        section
        for section, status in results["section_status"].items()
        if status == "failed"
    ]

    successful_sections = [
        section
        for section, status in results["section_status"].items()
        if status == "success"
    ]

    if not results["failed_sections"]:

        results["status"] = "success"

    elif successful_sections:

        results["status"] = "partial_success"

    else:

        results["status"] = "failed"

    return results


# ======================================================
# 8. TESTING
# ======================================================

if __name__ == "__main__":

    df = pd.read_csv(
        "evaluation/datasets/ecommerce_sales.csv"
    )

    print("\nRunning EDA Agent...\n")

    eda_results = run_eda_agent(df)

    print("\nEDA STATUS")
    print(eda_results["status"])

    print("\nSECTION STATUS")
    pprint(eda_results["section_status"])

    print("\nFAILED SECTIONS")
    pprint(eda_results["failed_sections"])

    print("\nGENERATED CHARTS")
    print(list(eda_results["charts"].keys()))

    print("\nCHART COLUMN SELECTIONS")
    pprint(eda_results["chart_selections"])

    print("\nTREND ANALYSIS")
    pprint(eda_results["trend_analysis"])

    print("\nERRORS")
    pprint(eda_results["errors"])

    print("\nERROR DETAILS")
    pprint(eda_results["error_details"])

    output_directory = Path(
        "evaluation/generated_charts"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    for chart_name, figure in eda_results["charts"].items():

        try:

            output_path = (
                output_directory /
                f"{chart_name}.html"
            )

            figure.write_html(str(output_path))

        except Exception as error:

            print(
                f"Unable to save {chart_name}: {error}"
            )

    print("\nCharts saved successfully.")
