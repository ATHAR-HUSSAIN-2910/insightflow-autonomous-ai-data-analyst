
import pandas as pd
import numpy as np


def detect_outliers(
    df: pd.DataFrame,
    z_threshold: float = 3.0
) -> dict:

    if z_threshold <= 0:
        return {
            "status": "error",
            "message": "Z-score threshold must be greater than zero."
        }

    numerical_columns = df.select_dtypes(include="number").columns

    if len(numerical_columns) == 0:
        return {
            "status": "insufficient_data",
            "message": "No numerical columns found."
        }

    results = {}

    for col in numerical_columns:

        values = df[col].dropna()

        if len(values) < 4 or values.nunique() < 2:
            results[col] = {
                "status": "insufficient_data",
                "message": "Not enough valid or varied numerical values."
            }
            continue

        # IQR Method
        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        iqr_mask = (values < lower_bound) | (values > upper_bound)
        iqr_outliers = values[iqr_mask]

        # Z-score Method
        mean = values.mean()
        std = values.std(ddof=0)

        if std > 0:
            z_scores = (values - mean) / std
            z_mask = z_scores.abs() > z_threshold
            z_outliers = values[z_mask]
        else:
            z_outliers = pd.Series(dtype=float)

        results[col] = {
            "status": "success",
            "total_valid_values": int(len(values)),

            "iqr_method": {
                "q1": float(q1),
                "q3": float(q3),
                "iqr": float(iqr),
                "lower_bound": float(lower_bound),
                "upper_bound": float(upper_bound),
                "outlier_count": int(len(iqr_outliers)),
                "outlier_percentage": round(
                    len(iqr_outliers) / len(values) * 100, 2
                ),
                "outliers": [
                    {
                        "row_index": index,
                        "value": float(value)
                    }
                    for index, value in iqr_outliers.items()
                ]
            },

            "z_score_method": {
                "threshold": z_threshold,
                "mean": float(mean),
                "standard_deviation": float(std),
                "outlier_count": int(len(z_outliers)),
                "outlier_percentage": round(
                    len(z_outliers) / len(values) * 100, 2
                ),
                "outliers": [
                    {
                        "row_index": index,
                        "value": float(value)
                    }
                    for index, value in z_outliers.items()
                ]
            }
        }

    return {
        "status": "success",
        "methods_used": ["IQR", "Z-score"],
        "outlier_analysis": results
    }


if __name__ == "__main__":

    df = pd.read_csv("evaluation/datasets/ecommerce_sales.csv")

    result = detect_outliers(df)

    from pprint import pprint
    pprint(result)
