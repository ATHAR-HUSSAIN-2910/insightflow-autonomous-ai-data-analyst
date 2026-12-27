
from pathlib import Path

import pandas as pd
import pytest

from agents.data_understanding_agent import (
    run_data_understanding_agent
)

from agents.eda_agent import (
    run_eda_agent
)

from agents.statistical_analysis_agent import (
    run_statistical_analysis_agent
)

from agents.insights_reporting_agent import (
    run_insights_reporting_agent
)


@pytest.fixture
def sample_df():
    dataset_path = (
        Path(__file__).resolve().parent.parent
        / "evaluation"
        / "datasets"
        / "ecommerce_sales.csv"
    )

    return pd.read_csv(dataset_path)


@pytest.fixture
def data_understanding_results(sample_df):
    return run_data_understanding_agent(sample_df)


@pytest.fixture
def eda_results(sample_df):
    return run_eda_agent(sample_df)


@pytest.fixture
def statistical_results(sample_df):
    return run_statistical_analysis_agent(sample_df)


# ======================================================
# 1. DATA UNDERSTANDING & QUALITY AGENT
# ======================================================

def test_data_understanding_agent_success(sample_df):
    result = run_data_understanding_agent(sample_df)

    assert result["status"] == "success"
    assert result["agent"] == "Data Understanding & Quality Agent"

    assert isinstance(result["dataset_profile"], dict)
    assert isinstance(result["quality_report"], dict)

    assert result["dataset_profile"]["rows"] == 300
    assert result["dataset_profile"]["columns"] == 12


def test_data_understanding_agent_invalid_input():
    with pytest.raises(TypeError):
        run_data_understanding_agent("invalid dataset")


def test_data_understanding_agent_empty_dataframe():
    with pytest.raises(ValueError):
        run_data_understanding_agent(pd.DataFrame())


# ======================================================
# 2. EDA AGENT
# ======================================================

def test_eda_agent_success(eda_results):
    assert eda_results["status"] in [
        "success",
        "partial_success"
    ]

    assert eda_results["agent"] == "EDA Agent"

    assert isinstance(
        eda_results["descriptive_statistics"],
        dict
    )

    assert isinstance(
        eda_results["correlations"],
        dict
    )

    assert isinstance(
        eda_results["categorical_analysis"],
        dict
    )

    assert isinstance(
        eda_results["outlier_analysis"],
        dict
    )

    assert isinstance(
        eda_results["charts"],
        dict
    )

    assert len(eda_results["charts"]) > 0


def test_eda_agent_chart_selections(eda_results):
    selections = eda_results["chart_selections"]

    assert selections["selected_metric"] == "sales"
    assert selections["selected_category"] == "category"

    assert "quantity" in selections["numerical_columns"]
    assert "order_id" not in selections["numerical_columns"]


def test_eda_agent_invalid_input():
    with pytest.raises(TypeError):
        run_eda_agent("invalid dataset")


def test_eda_agent_empty_dataframe():
    with pytest.raises(ValueError):
        run_eda_agent(pd.DataFrame())


# ======================================================
# 3. STATISTICAL ANALYSIS AGENT
# ======================================================

def test_statistical_analysis_agent_success(
    statistical_results
):
    assert statistical_results["status"] in [
        "success",
        "partial_success"
    ]

    assert (
        statistical_results["agent"]
        == "Statistical Analysis Agent"
    )

    assert isinstance(
        statistical_results["hypothesis_tests"],
        dict
    )

    assert isinstance(
        statistical_results["errors"],
        list
    )

    assert (
        statistical_results["correlation_analysis"]
        is not None
    )


def test_statistical_analysis_agent_pearson_test(
    statistical_results
):
    tests = statistical_results["hypothesis_tests"]

    assert "pearson_correlation" in tests

    pearson_result = tests["pearson_correlation"]

    assert pearson_result["status"] == "success"
    assert pearson_result["p_value"] is not None


def test_statistical_analysis_agent_invalid_input():
    with pytest.raises(TypeError):
        run_statistical_analysis_agent("invalid dataset")


def test_statistical_analysis_agent_empty_dataframe():
    with pytest.raises(ValueError):
        run_statistical_analysis_agent(pd.DataFrame())


# ======================================================
# 4. INSIGHTS & REPORTING AGENT
# ======================================================

def test_insights_reporting_agent_success(
    data_understanding_results,
    eda_results,
    statistical_results
):
    result = run_insights_reporting_agent(
        data_understanding_results=data_understanding_results,
        eda_results=eda_results,
        statistical_results=statistical_results,
        dataset_name="ecommerce_sales.csv"
    )

    assert result["status"] == "success"

    assert (
        result["agent"]
        == "Insights & Reporting Agent"
    )

    assert isinstance(result["executive_summary"], str)
    assert result["executive_summary"]

    assert isinstance(result["key_insights"], list)
    assert isinstance(result["recommendations"], list)
    assert isinstance(result["limitations"], list)

    assert isinstance(result["report_data"], dict)

    assert (
        result["report_data"]["dataset_name"]
        == "ecommerce_sales.csv"
    )


def test_insights_reporting_agent_invalid_input():
    with pytest.raises(TypeError):
        run_insights_reporting_agent(
            data_understanding_results="invalid",
            eda_results={},
            statistical_results={}
        )
