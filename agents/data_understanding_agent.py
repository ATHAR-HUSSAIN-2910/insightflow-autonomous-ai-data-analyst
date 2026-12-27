
import pandas as pd

from tools.profiling import profile_dataset
from tools.data_quality import analyse_data_quality


def run_data_understanding_agent(df: pd.DataFrame) -> dict:

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    # Step 1: Understand dataset structure
    dataset_profile = profile_dataset(df)

    # Step 2: Analyse dataset quality
    quality_report = analyse_data_quality(df)

    # Step 3: Combine results
    return {
        "agent": "Data Understanding & Quality Agent",
        "status": "success",
        "dataset_profile": dataset_profile,
        "quality_report": quality_report
    }



if __name__ == "__main__":

    from pprint import pprint

    df = pd.read_csv(
        "evaluation/datasets/ecommerce_sales.csv"
    )

    result = run_data_understanding_agent(df)

    pprint(result)
