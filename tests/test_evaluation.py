"""Deterministic regression checks for InsightFlow evaluation components."""
from pathlib import Path

import pandas as pd
import pytest

from evaluation.run_evaluation import run_component_evaluation


@pytest.fixture(scope="module")
def evaluation_df():
    dataset = (
        Path(__file__).resolve().parents[1]
        / "evaluation"
        / "datasets"
        / "ecommerce_sales.csv"
    )
    return pd.read_csv(dataset)


@pytest.fixture(scope="module")
def evaluation_result(evaluation_df):
    return run_component_evaluation(evaluation_df)


def test_component_evaluation_returns_scored_checks(evaluation_result):
    assert evaluation_result["total"] >= 8
    assert evaluation_result["passed"] == evaluation_result["total"]
    assert evaluation_result["score"] == 1.0
    assert all(check["passed"] for check in evaluation_result["checks"])


def test_component_evaluation_includes_core_quality_metrics(evaluation_result):
    names = {check["name"] for check in evaluation_result["checks"]}

    assert {
        "dataset_shape",
        "duplicate_detection",
        "missing_value_detection",
        "eda_sales_mean",
        "eda_pearson_correlation",
        "pearson_test_result",
        "insights_report_generation"
    }.issubset(names)
