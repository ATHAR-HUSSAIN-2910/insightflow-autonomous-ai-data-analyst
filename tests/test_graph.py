
from pathlib import Path

import pandas as pd
import pytest

from agents.graph import run_analysis


@pytest.fixture
def sample_df():
    dataset_path = (
        Path(__file__).resolve().parent.parent
        / "evaluation"
        / "datasets"
        / "ecommerce_sales.csv"
    )

    return pd.read_csv(dataset_path)


def test_complete_analysis_graph(sample_df):

    result = run_analysis(
        df=sample_df,
        user_query=(
            "Show me monthly sales trends and "
            "product category performance."
        ),
        dataset_name="ecommerce_sales.csv"
    )

    # Diagnostic information

    print("\n========== GRAPH DEBUG INFORMATION ==========")

    print("\nEXECUTION STATUS:")
    print(result.get("execution_status"))

    print("\nSTATUS:")
    print(result.get("status"))

    print("\nREQUESTED AGENTS:")
    print(result.get("requested_agents"))

    print("\nCOMPLETED AGENTS:")
    print(result.get("completed_agents"))

    print("\nFAILED AGENTS:")
    print(result.get("failed_agents"))

    print("\nERRORS:")
    print(result.get("errors"))

    print("\nAGENT RESULTS:")
    for agent, agent_result in result.get("agent_results", {}).items():
        print(f"\n{agent}:")
        print(agent_result)

    print("\n==============================================")

    # Assertions

    assert isinstance(result, dict)
    assert result.get("execution_status") == "completed"

    requested_agents = result.get("requested_agents")
    completed_agents = result.get("completed_agents")

    assert isinstance(requested_agents, list)
    assert isinstance(completed_agents, list)

    assert "data_understanding" in completed_agents
    assert "eda" in completed_agents
    assert "insights_reporting" in completed_agents

    assert set(requested_agents).issubset(set(completed_agents))

    assert result.get("errors") == []
    assert result.get("final_response")
