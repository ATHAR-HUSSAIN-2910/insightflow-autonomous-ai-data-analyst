
import pandas as pd


def analyse_categories(
    df: pd.DataFrame,
    categorical_columns: list[str] | None = None,
    numerical_columns: list[str] | None = None,
    top_n: int = 5,
    rare_threshold: float = 5.0
) -> dict:

    if top_n < 1:
        return {
            "status": "error",
            "message": "top_n must be at least 1."
        }

    if not 0 <= rare_threshold <= 100:
        return {
            "status": "error",
            "message": "rare_threshold must be between 0 and 100."
        }

    if categorical_columns is None:
        categorical_columns = df.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist()

    if numerical_columns is None:
        numerical_columns = df.select_dtypes(
            include="number"
        ).columns.tolist()

    missing_columns = [
        col for col in categorical_columns + numerical_columns
        if col not in df.columns
    ]

    if missing_columns:
        return {
            "status": "error",
            "message": f"Columns not found: {missing_columns}"
        }

    results = {}

    for cat_col in categorical_columns:

        values = df[cat_col].dropna()
        frequencies = values.value_counts()
        percentages = values.value_counts(normalize=True) * 100

        category_distribution = {
            str(category): {
                "count": int(frequencies[category]),
                "percentage": round(float(percentages[category]), 2)
            }
            for category in frequencies.index
        }

        rare_categories = [
            str(category)
            for category in percentages.index
            if percentages[category] < rare_threshold
        ]

        group_analysis = {}

        for num_col in numerical_columns:

            grouped = df.groupby(cat_col, observed=True)[num_col].agg(
                ["count", "sum", "mean", "median", "min", "max"]
            )

            group_analysis[num_col] = {
                str(category): {
                    "count": int(row["count"]),
                    "sum": float(row["sum"]),
                    "mean": float(row["mean"]),
                    "median": float(row["median"]),
                    "minimum": float(row["min"]),
                    "maximum": float(row["max"])
                }
                for category, row in grouped.iterrows()
            }

        results[cat_col] = {
            "unique_count": int(values.nunique()),
            "most_frequent_category": (
                str(frequencies.index[0])
                if not frequencies.empty else None
            ),
            "least_frequent_category": (
                str(frequencies.index[-1])
                if not frequencies.empty else None
            ),
            "top_categories": [
                {
                    "category": str(category),
                    "count": int(frequencies[category]),
                    "percentage": round(float(percentages[category]), 2)
                }
                for category in frequencies.head(top_n).index
            ],
            "rare_categories": rare_categories,
            "category_distribution": category_distribution,
            "group_analysis": group_analysis
        }

    return {
        "status": "success",
        "categorical_analysis": results
    }


if __name__ == "__main__":

    df = pd.read_csv("evaluation/datasets/ecommerce_sales.csv")

    result = analyse_categories(
        df,
        categorical_columns=["category", "city", "payment_method"],
        numerical_columns=["sales", "quantity", "unit_price"],
        top_n=5,
        rare_threshold=5.0
    )

    from pprint import pprint
    pprint(result)
