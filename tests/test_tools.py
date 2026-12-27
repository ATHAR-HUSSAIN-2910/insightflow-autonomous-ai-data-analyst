
import pandas as pd
import pytest

from tools.profiling import profile_dataset
from tools.data_quality import analyse_data_quality
from tools.statistics import calculate_descriptive_statistics
from tools.correlation import analyse_correlations
from tools.trends import analyse_trends
from tools.categorical_analysis import analyse_categories
from tools.outlier_detection import detect_outliers
from tools.hypothesis_testing import run_hypothesis_test
from tools.visualization import create_chart


@pytest.fixture
def sample_df():
    """Create a small dataset for testing analysis tools."""
    return pd.DataFrame({
        "order_date": pd.date_range(
            start="2025-01-01",
            periods=10,
            freq="D"
        ),
        "city": [
            "Hyderabad", "Mumbai", "Delhi", "Hyderabad",
            "Mumbai", "Delhi", "Hyderabad", "Mumbai",
            "Delhi", "Hyderabad"
        ],
        "category": [
            "Electronics", "Clothing", "Grocery", "Electronics",
            "Clothing", "Grocery", "Electronics", "Clothing",
            "Grocery", "Electronics"
        ],
        "quantity": [2, 3, 1, 4, 2, 5, 3, 2, 4, 6],
        "sales": [200, 300, 100, 400, 200, 500, 300, 200, 400, 600]
    })


def test_profile_dataset(sample_df):
    result = profile_dataset(sample_df)

    assert isinstance(result, dict)
    assert result["rows"] == 10
    assert result["columns"] == 5


def test_data_quality(sample_df):
    result = analyse_data_quality(sample_df)

    assert isinstance(result, dict)
    assert "total_detected_issues" in result


def test_descriptive_statistics(sample_df):
    result = calculate_descriptive_statistics(sample_df)

    assert isinstance(result, dict)
    assert result


def test_correlations(sample_df):
    result = analyse_correlations(sample_df)

    assert isinstance(result, dict)
    assert result


def test_trends(sample_df):
    result = analyse_trends(
        sample_df,
        date_column="order_date",
        value_columns=["quantity", "sales"],
        frequency="ME",
        aggregation={
            "quantity": "sum",
            "sales": "sum"
        }
    )

    assert isinstance(result, dict)
    assert result


def test_categorical_analysis(sample_df):
    result = analyse_categories(
        sample_df,
        categorical_columns=["city", "category"],
        numerical_columns=["quantity", "sales"]
    )

    assert isinstance(result, dict)
    assert result


def test_outlier_detection(sample_df):
    result = detect_outliers(sample_df)

    assert isinstance(result, dict)
    assert result


def test_independent_t_test(sample_df):
    result = run_hypothesis_test(
        sample_df,
        test_type="independent_t_test",
        column_1="sales",
        group_column="city"
    )

    assert isinstance(result, dict)
    assert result


def test_pearson_correlation_test(sample_df):
    result = run_hypothesis_test(
        sample_df,
        test_type="pearson_correlation",
        column_1="quantity",
        column_2="sales"
    )

    assert isinstance(result, dict)
    assert result


def test_create_histogram(sample_df):
    result = create_chart(
        sample_df,
        chart_type="histogram",
        x_column="sales",
        title="Sales Distribution"
    )

    assert result is not None
