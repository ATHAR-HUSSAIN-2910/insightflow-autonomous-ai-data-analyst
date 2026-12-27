
import pandas as pd
import numpy as np


def analyse_data_quality(df: pd.DataFrame) -> dict:

    total_rows, total_columns = df.shape

    # 1. Missing values per column
    missing_values = df.isna().sum().astype(int).to_dict()

    # 2. Missing value percentage
    missing_percentage = (
        (df.isna().sum() / total_rows * 100).round(2).to_dict()
        if total_rows > 0 else {}
    )

    # 3. Rows containing missing values
    rows_with_missing_values = int(df.isna().any(axis=1).sum())

    # 4. Duplicate rows and percentage
    duplicate_rows = int(df.duplicated().sum())
    duplicate_percentage = (
        round((duplicate_rows / total_rows) * 100, 2)
        if total_rows > 0 else 0.0
    )

    # 5. Constant columns
    constant_columns = [
        col for col in df.columns
        if df[col].nunique(dropna=False) <= 1
    ]

    # 6. Empty rows and columns
    empty_rows = int(df.isna().all(axis=1).sum())
    empty_columns = [
        col for col in df.columns
        if df[col].isna().all()
    ]

    # 7. Mixed data types
    mixed_data_types = {}

    for col in df.columns:
        types = df[col].dropna().map(
            lambda value: type(value).__name__
        ).unique().tolist()

        if len(types) > 1:
            mixed_data_types[col] = types

    # 8. Inconsistent categorical values
    categorical_columns = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    inconsistent_categories = {}

    for col in categorical_columns:
        values = df[col].dropna().astype(str)
        normalized_values = values.str.strip().str.lower()

        if normalized_values.nunique() < values.nunique():
            inconsistent_categories[col] = (
                values[normalized_values.duplicated(keep=False)]
                .unique().tolist()
            )

    # 9. Potential outliers using IQR
    potential_outliers = {}

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns

    for col in numerical_columns:
        values = df[col].dropna()

        if len(values) < 4 or values.nunique() < 2:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outlier_count = int(
            ((values < lower_bound) | (values > upper_bound)).sum()
        )

        if outlier_count > 0:
            potential_outliers[col] = {
                "count": outlier_count,
                "lower_bound": float(lower_bound),
                "upper_bound": float(upper_bound)
            }

    # 10. Overall quality summary and recommendations
    recommendations = []

    for col, count in missing_values.items():
        if count > 0:
            recommendations.append(
                f"Investigate missing values in '{col}'."
            )

    if duplicate_rows > 0:
        recommendations.append(
            "Review duplicate rows before deciding whether to remove them."
        )

    if constant_columns:
        recommendations.append(
            f"Review constant columns: {constant_columns}."
        )

    if empty_columns:
        recommendations.append(
            f"Review completely empty columns: {empty_columns}."
        )

    if mixed_data_types:
        recommendations.append(
            "Investigate columns containing mixed data types."
        )

    if inconsistent_categories:
        recommendations.append(
            "Standardize inconsistent categorical values where appropriate."
        )

    if potential_outliers:
        recommendations.append(
            "Investigate potential outliers; unusual values are not necessarily errors."
        )

    total_issues = (
        sum(missing_values.values())
        + duplicate_rows
        + empty_rows
        + len(constant_columns)
        + len(empty_columns)
        + sum(item["count"] for item in potential_outliers.values())
        + sum(len(types) for types in mixed_data_types.values())
        + len(inconsistent_categories)
    )

    return {
        "dataset_shape": {
            "rows": total_rows,
            "columns": total_columns
        },
        "missing_values": missing_values,
        "missing_percentage": missing_percentage,
        "rows_with_missing_values": rows_with_missing_values,
        "duplicate_rows": duplicate_rows,
        "duplicate_percentage": duplicate_percentage,
        "constant_columns": constant_columns,
        "empty_rows": empty_rows,
        "empty_columns": empty_columns,
        "mixed_data_types": mixed_data_types,
        "inconsistent_categories": inconsistent_categories,
        "potential_outliers": potential_outliers,
        "total_detected_issues": total_issues,
        "recommendations": recommendations
    }
