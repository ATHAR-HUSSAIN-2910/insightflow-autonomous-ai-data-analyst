
import pandas as pd


SUPPORTED_AGGREGATIONS = {
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "count"
}


def analyse_trends(
    df: pd.DataFrame,
    date_column: str,
    value_columns: list[str],
    frequency: str = "ME",
    aggregation: str | dict = "sum"
) -> dict:

    # --------------------------------------------------
    # 1. VALIDATE INPUTS
    # --------------------------------------------------

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if date_column not in df.columns:
        return {
            "status": "error",
            "message": f"Date column '{date_column}' not found."
        }

    missing_columns = [
        col for col in value_columns
        if col not in df.columns
    ]

    if missing_columns:
        return {
            "status": "error",
            "message": f"Columns not found: {missing_columns}"
        }

    if not value_columns:
        return {
            "status": "error",
            "message": "At least one numerical column is required."
        }

    # --------------------------------------------------
    # 2. VALIDATE AGGREGATION CONFIGURATION
    # --------------------------------------------------

    if isinstance(aggregation, str):

        if aggregation not in SUPPORTED_AGGREGATIONS:
            return {
                "status": "error",
                "message": (
                    f"Unsupported aggregation: {aggregation}. "
                    f"Supported methods: {sorted(SUPPORTED_AGGREGATIONS)}"
                )
            }

        aggregation_map = {
            col: aggregation for col in value_columns
        }

    elif isinstance(aggregation, dict):

        aggregation_map = {}

        for col in value_columns:

            method = aggregation.get(col, "sum")

            if method not in SUPPORTED_AGGREGATIONS:
                return {
                    "status": "error",
                    "message": (
                        f"Unsupported aggregation '{method}' "
                        f"for column '{col}'."
                    )
                }

            aggregation_map[col] = method

    else:
        return {
            "status": "error",
            "message": (
                "Aggregation must be a string or a dictionary."
            )
        }

    # --------------------------------------------------
    # 3. PREPARE DATA
    # --------------------------------------------------

    try:

        working_df = df[
            [date_column] + value_columns
        ].copy()

        working_df[date_column] = pd.to_datetime(
            working_df[date_column],
            errors="coerce"
        )

        working_df = working_df.dropna(
            subset=[date_column]
        )

        if working_df.empty:
            return {
                "status": "error",
                "message": "No valid dates found in the date column."
            }

        for col in value_columns:
            working_df[col] = pd.to_numeric(
                working_df[col],
                errors="coerce"
            )

        working_df = (
            working_df
            .set_index(date_column)
            .sort_index()
        )

        # --------------------------------------------------
        # 4. CALCULATE TRENDS
        # --------------------------------------------------

        trend_results = {}

        for col in value_columns:

            series = working_df[col].dropna()

            if series.empty:
                trend_results[col] = {
                    "status": "insufficient_data",
                    "message": "No valid numerical values found."
                }
                continue

            method = aggregation_map[col]

            # Apply the selected aggregation method.
            grouped = (
                series
                .resample(frequency)
                .agg(method)
                .dropna()
            )

            if grouped.empty:
                trend_results[col] = {
                    "status": "insufficient_data",
                    "message": "No usable time periods found."
                }
                continue

            # Period-over-period percentage change.
            percentage_change = grouped.pct_change() * 100

            # Overall percentage change.
            first_value = float(grouped.iloc[0])
            last_value = float(grouped.iloc[-1])

            if len(grouped) >= 2 and first_value != 0:

                overall_change = round(
                    (
                        (last_value - first_value)
                        / abs(first_value)
                    ) * 100,
                    2
                )

            else:
                overall_change = None

            # Trend direction.
            if len(grouped) < 2:
                direction = "insufficient data"

            elif last_value > first_value:
                direction = "increasing"

            elif last_value < first_value:
                direction = "decreasing"

            else:
                direction = "stable"

            trend_results[col] = {
                "status": "success",
                "aggregation": method,
                "period_values": {
                    str(index): round(float(value), 2)
                    for index, value in grouped.items()
                },
                "highest_period": str(grouped.idxmax()),
                "lowest_period": str(grouped.idxmin()),
                "percentage_change": {
                    str(index): (
                        round(float(value), 2)
                        if pd.notna(value)
                        else None
                    )
                    for index, value in percentage_change.items()
                },
                "overall_change_percentage": overall_change,
                "trend_direction": direction
            }

        # --------------------------------------------------
        # 5. FINAL RESULT
        # --------------------------------------------------

        return {
            "status": "success",
            "date_column": date_column,
            "frequency": frequency,
            "aggregation_methods": aggregation_map,
            "trends": trend_results
        }

    except (ValueError, TypeError) as error:

        return {
            "status": "error",
            "message": str(error)
        }


# ======================================================
# TESTING
# ======================================================

if __name__ == "__main__":

    df = pd.read_csv(
        "evaluation/datasets/ecommerce_sales.csv"
    )

    result = analyse_trends(
        df=df,
        date_column="order_date",
        value_columns=[
            "sales",
            "quantity",
            "unit_price",
            "discount_percent",
            "customer_rating"
        ],
        frequency="ME",
        aggregation={
            "sales": "sum",
            "quantity": "sum",
            "unit_price": "mean",
            "discount_percent": "mean",
            "customer_rating": "mean"
        }
    )

    from pprint import pprint
    pprint(result)
