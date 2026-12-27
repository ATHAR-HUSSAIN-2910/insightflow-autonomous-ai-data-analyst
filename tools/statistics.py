
import pandas as pd


def calculate_descriptive_statistics(df: pd.DataFrame) -> dict:

    numerical_columns = df.select_dtypes(include="number").columns
    categorical_columns = df.select_dtypes(
        include=["object", "string", "category"]
    ).columns

    numerical_statistics = {}

    for col in numerical_columns:

        values = df[col].dropna()

        if values.empty:
            numerical_statistics[col] = {
                "count": 0,
                "mean": None,
                "median": None,
                "mode": [],
                "standard_deviation": None,
                "variance": None,
                "minimum": None,
                "maximum": None,
                "range": None,
                "q1": None,
                "q2": None,
                "q3": None,
                "iqr": None,
                "skewness": None
            }
            continue

        q1 = values.quantile(0.25)
        q2 = values.quantile(0.50)
        q3 = values.quantile(0.75)

        numerical_statistics[col] = {
            "count": int(values.count()),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "mode": values.mode().tolist(),
            "standard_deviation": float(values.std()),
            "variance": float(values.var()),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "range": float(values.max() - values.min()),
            "q1": float(q1),
            "q2": float(q2),
            "q3": float(q3),
            "iqr": float(q3 - q1),
            "skewness": (
                float(values.skew())
                if len(values) >= 3 else None
            )
        }

    categorical_statistics = {}

    for col in categorical_columns:

        values = df[col].dropna()
        frequencies = values.value_counts()

        categorical_statistics[col] = {
            "unique_count": int(values.nunique()),
            "most_frequent_value": (
                str(frequencies.index[0])
                if not frequencies.empty else None
            ),
            "most_frequent_count": (
                int(frequencies.iloc[0])
                if not frequencies.empty else 0
            ),
            "value_distribution": {
                str(key): int(value)
                for key, value in frequencies.items()
            }
        }

    return {
        "numerical_statistics": numerical_statistics,
        "categorical_statistics": categorical_statistics
    }
