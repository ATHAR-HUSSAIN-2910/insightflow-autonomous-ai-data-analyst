
import pandas as pd


def profile_dataset(df: pd.DataFrame) -> dict:
    """
    Generate a basic profile of the provided DataFrame.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    total_rows, total_columns = df.shape

    column_names = df.columns.to_list()
    data_types = df.dtypes.astype(str).to_dict()

    numerical_columns = (
        df.select_dtypes(include="number").columns.to_list()
    )

    categorical_columns = (
        df.select_dtypes(
            include=["object", "string", "category"]
        ).columns.to_list()
    )

    missing_values = df.isna().sum().astype(int).to_dict()
    duplicate_rows = int(df.duplicated().sum())

    return {
        "rows": total_rows,
        "columns": total_columns,
        "column_names": column_names,
        "data_types": data_types,
        "numerical_columns": numerical_columns,
        "categorical_columns": categorical_columns,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows
    }
