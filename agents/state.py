
from typing import TypedDict, Any, Annotated
import operator

import pandas as pd


class AnalystState(TypedDict, total=False):

    # Dataset information
    df: pd.DataFrame
    dataset_id: str
    dataset_name: str

    # User request
    user_query: str

    # Supervisor planning
    analysis_plan: str
    requested_agents: list[str]

    # Specialist agent results
    data_understanding_results: dict[str, Any]
    eda_results: dict[str, Any]
    statistical_results: dict[str, Any]
    insights_results: dict[str, Any]

    # Final output
    final_response: str
    report_data: dict[str, Any]
    status: str

    # Execution tracking
    execution_status: str

    # Reducer-backed lists: parallel nodes append new items
    errors: Annotated[list[str], operator.add]
    completed_agents: Annotated[list[str], operator.add]
    failed_agents: Annotated[list[str], operator.add]
