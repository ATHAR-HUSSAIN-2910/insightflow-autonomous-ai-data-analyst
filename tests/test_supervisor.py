
from pathlib import Path

import pandas as pd
import pytest

from agents.supervisor_agent import run_supervisor_agent


@pytest.fixture
def sample_df():
    dataset_path = (
        Path(__file__).resolve().parent.parent
        / "evaluation"
        / "datasets"
        / "ecommerce_sales.csv"
    )

    return pd.read_csv(dataset_path)


def test_supervisor_creates_analysis_plan(sample_df):
    state = {
        "df": sample_df,
        "user_query": (
            "Analyse monthly sales trends and identify "
            "the best-performing product categories."
        )
    }

    result = run_supervisor_agent(state)

    assert isinstance(result, dict)
    assert result.get("execution_status") == "planned"
    assert isinstance(result.get("analysis_plan"), str)
    assert result.get("analysis_plan").strip()

    requested_agents = result.get("requested_agents")

    assert isinstance(requested_agents, list)
    assert "data_understanding" in requested_agents
    assert "insights_reporting" in requested_agents

    assert result.get("errors") == []
