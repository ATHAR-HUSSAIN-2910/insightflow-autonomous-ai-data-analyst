
import pandas as pd
import numpy as np


def run_insights_reporting_agent(
    data_understanding_results: dict,
    eda_results: dict,
    statistical_results: dict,
    dataset_name: str = "uploaded_dataset.csv"
) -> dict:

    # --------------------------------------------------
    # 1. VALIDATE INPUTS
    # --------------------------------------------------

    inputs = {
        "data_understanding": data_understanding_results,
        "eda": eda_results,
        "statistical": statistical_results
    }

    for name, result in inputs.items():
        if not isinstance(result, dict):
            raise TypeError(
                f"{name} results must be a dictionary."
            )

    errors = []

    # --------------------------------------------------
    # 2. EXTRACT RESULTS
    # --------------------------------------------------

    dataset_profile = data_understanding_results.get(
        "dataset_profile", {}
    )

    quality_report = data_understanding_results.get(
        "quality_report", {}
    )

    descriptive_statistics = eda_results.get(
        "descriptive_statistics", {}
    )

    correlation_analysis = eda_results.get(
        "correlations",
        eda_results.get("correlation_analysis", {})
    )

    trend_analysis = eda_results.get(
        "trend_analysis", {}
    )

    categorical_analysis = eda_results.get(
        "categorical_analysis", {}
    )

    outlier_analysis = eda_results.get(
        "outlier_analysis", {}
    )

    statistical_tests = statistical_results.get(
        "hypothesis_tests", {}
    )

    charts = eda_results.get("charts", {})

    statistical_analysis_requested = bool(
        statistical_results
    )

    # --------------------------------------------------
    # 3. DATASET OVERVIEW
    # --------------------------------------------------

    dataset_overview = {
        "dataset_name": dataset_name,
        "rows": dataset_profile.get("rows"),
        "columns": dataset_profile.get("columns"),
        "column_names": dataset_profile.get(
            "column_names", []
        ),
        "data_types": dataset_profile.get(
            "data_types", {}
        ),
        "numerical_columns": dataset_profile.get(
            "numerical_columns", []
        ),
        "categorical_columns": dataset_profile.get(
            "categorical_columns", []
        )
    }

    # --------------------------------------------------
    # 4. DATA QUALITY FINDINGS
    # --------------------------------------------------

    missing_values = quality_report.get(
        "missing_values", {}
    )

    missing_percentage = quality_report.get(
        "missing_percentage", {}
    )

    quality_recommendations = quality_report.get(
        "recommendations", []
    )

    # Remove generic missing-value recommendations.
    # Exact recommendations will be generated below.

    filtered_quality_recommendations = []

    if isinstance(quality_recommendations, list):

        for recommendation in quality_recommendations:

            recommendation_text = str(recommendation)

            if recommendation_text.startswith(
                "Investigate missing values in '"
            ):
                continue

            filtered_quality_recommendations.append(
                recommendation_text
            )

    data_quality_findings = {
        "missing_values": missing_values,
        "missing_percentage": missing_percentage,
        "duplicate_rows": quality_report.get(
            "duplicate_rows", 0
        ),
        "constant_columns": quality_report.get(
            "constant_columns", []
        ),
        "inconsistent_categories": quality_report.get(
            "inconsistent_categories", {}
        ),
        "potential_outliers": quality_report.get(
            "potential_outliers", {}
        ),
        "recommendations": filtered_quality_recommendations,
        "total_detected_issues": quality_report.get(
            "total_detected_issues"
        )
    }

    # --------------------------------------------------
    # 5. GENERATE EVIDENCE-BASED KEY INSIGHTS
    # --------------------------------------------------

    key_insights = []

    # --------------------------------------------------
    # 5A. CORRELATION INSIGHTS
    # --------------------------------------------------

    strong_correlations = []

    if isinstance(correlation_analysis, dict):

        strong_correlations = correlation_analysis.get(
            "strong_correlations", []
        )

    for pair in strong_correlations:

        if not isinstance(pair, dict):
            continue

        column_1 = pair.get("column_1")
        column_2 = pair.get("column_2")

        pearson_value = pair.get(
            "pearson_correlation"
        )

        spearman_value = pair.get(
            "spearman_correlation"
        )

        direction = pair.get(
            "direction", "unknown"
        )

        key_insights.append({
            "type": "correlation",
            "finding": (
                f"{column_1} and {column_2} have a "
                f"{pair.get('strength', 'detected')} "
                f"{direction} association."
            ),
            "evidence": {
                "pearson_correlation": pearson_value,
                "spearman_correlation": spearman_value
            },
            "caution": (
                "Correlation does not establish causation."
            )
        })

        if (
            isinstance(pearson_value, (int, float))
            and isinstance(spearman_value, (int, float))
            and abs(pearson_value - spearman_value) >= 0.30
        ):

            key_insights.append({
                "type": "correlation_diagnostic",
                "finding": (
                    f"The Pearson and Spearman correlation "
                    f"values for {column_1} and {column_2} "
                    f"differ substantially."
                ),
                "evidence": {
                    "pearson_correlation": pearson_value,
                    "spearman_correlation": spearman_value,
                    "absolute_difference": round(
                        abs(pearson_value - spearman_value),
                        4
                    )
                },
                "caution": (
                    "Investigate potential outliers, "
                    "nonlinear relationships and data "
                    "distribution before interpreting "
                    "the relationship."
                )
            })

    # --------------------------------------------------
    # 5B. STATISTICAL TEST INSIGHTS
    # --------------------------------------------------

    successful_statistical_tests = []

    if isinstance(statistical_tests, dict):

        for test_name, test_result in statistical_tests.items():

            if not isinstance(test_result, dict):
                continue

            if test_result.get("status") != "success":
                continue

            p_value = test_result.get("p_value")

            if (
                not isinstance(p_value, (int, float))
                or not np.isfinite(p_value)
            ):
                continue

            successful_statistical_tests.append(
                (test_name, test_result)
            )

            decision = test_result.get("decision")

            key_insights.append({
                "type": "hypothesis_test",
                "finding": (
                    f"{test_result.get('test_name', test_name)}: "
                    f"{decision}"
                ),
                "evidence": {
                    "test_statistic": test_result.get(
                        "test_statistic"
                    ),
                    "p_value": p_value,
                    "significance_level": test_result.get(
                        "significance_level"
                    )
                },
                "interpretation": test_result.get(
                    "interpretation"
                )
            })

    # --------------------------------------------------
    # 5C. TREND INSIGHTS
    # --------------------------------------------------

    trend_results = (
        trend_analysis.get("trends", trend_analysis)
        if isinstance(trend_analysis, dict)
        else {}
    )

    successful_trends = []

    if isinstance(trend_results, dict):

        for column, trend_result in trend_results.items():

            if not isinstance(trend_result, dict):
                continue

            if trend_result.get("status") != "success":
                continue

            period_values = trend_result.get(
                "period_values", {}
            )

            if not isinstance(period_values, dict):
                continue

            valid_values = []

            for period, value in period_values.items():

                if (
                    isinstance(value, (int, float))
                    and np.isfinite(value)
                ):
                    valid_values.append((period, value))

            if len(valid_values) < 2:
                continue

            first_period, first_value = valid_values[0]
            last_period, last_value = valid_values[-1]

            overall_change = trend_result.get(
                "overall_change_percentage",
                trend_result.get("overall_change_percent")
            )

            aggregation = trend_result.get(
                "aggregation", "unknown"
            )

            if (
                not isinstance(overall_change, (int, float))
                or not np.isfinite(overall_change)
            ):
                continue

            successful_trends.append({
                "column": column,
                "aggregation": aggregation,
                "period_values": period_values
            })

            if overall_change > 0:
                comparison_direction = "increased"

            elif overall_change < 0:
                comparison_direction = "decreased"

            else:
                comparison_direction = "remained unchanged"

            finding = (
                f"The monthly {aggregation} of {column} "
                f"{comparison_direction} by "
                f"{abs(overall_change):.2f}% between "
                f"{first_period} and {last_period}."
            )

            key_insights.append({
                "type": "trend_endpoint_comparison",
                "finding": finding,
                "evidence": {
                    "column": column,
                    "aggregation": aggregation,
                    "first_period": first_period,
                    "first_period_value": first_value,
                    "last_period": last_period,
                    "last_period_value": last_value,
                    "endpoint_change_percentage": round(
                        overall_change, 2
                    ),
                    "observed_periods": len(valid_values),
                    "highest_period": trend_result.get(
                        "highest_period"
                    ),
                    "lowest_period": trend_result.get(
                        "lowest_period"
                    )
                },
                "caution": (
                    "This is a comparison between the first "
                    "and last observed periods only. It does "
                    "not establish a sustained or continuous "
                    "trend. Intermediate periods may fluctuate."
                )
            })

    # --------------------------------------------------
    # 6. GENERATE RECOMMENDATIONS
    # --------------------------------------------------

    recommendations = []

    # 6A. Existing data quality recommendations

    for recommendation in filtered_quality_recommendations:

        recommendations.append({
            "area": "Data Quality",
            "recommendation": recommendation
        })

    # 6B. Exact missing-value recommendations

    row_count = quality_report.get(
        "dataset_shape", {}
    ).get(
        "rows",
        dataset_overview.get("rows")
    )

    if isinstance(missing_values, dict):

        for column, count in missing_values.items():

            if not isinstance(count, (int, float)):
                continue

            if count <= 0:
                continue

            percentage = None

            if isinstance(missing_percentage, dict):
                percentage = missing_percentage.get(column)

            if percentage is None and row_count:

                percentage = (
                    count / row_count
                ) * 100

            if (
                not isinstance(percentage, (int, float))
                or not np.isfinite(percentage)
            ):
                percentage = 0.0

            recommendations.append({
                "area": "Data Quality",
                "recommendation": (
                    f"Column '{column}' contains "
                    f"{int(count)} missing values "
                    f"({percentage:.2f}% of rows). "
                    f"Investigate the cause and choose "
                    f"an appropriate handling strategy."
                )
            })

    # 6C. Correlation recommendations

    for pair in strong_correlations:

        if not isinstance(pair, dict):
            continue

        recommendations.append({
            "area": "Relationship Analysis",
            "recommendation": (
                f"Investigate the relationship between "
                f"{pair.get('column_1')} and "
                f"{pair.get('column_2')} before making "
                f"business decisions based on it."
            )
        })

    # 6D. Pearson-Spearman diagnostic recommendations

    for insight in key_insights:

        if insight.get("type") == "correlation_diagnostic":

            recommendations.append({
                "area": "Correlation Diagnostics",
                "recommendation": (
                    "Investigate outliers, nonlinear patterns "
                    "and the distribution of the variables "
                    "because Pearson and Spearman correlations "
                    "differ substantially."
                )
            })

    # 6E. Statistically significant test recommendations

    for test_name, test_result in successful_statistical_tests:

        p_value = test_result.get("p_value")

        alpha = test_result.get(
            "significance_level", 0.05
        )

        if (
            isinstance(alpha, (int, float))
            and p_value < alpha
        ):

            recommendations.append({
                "area": "Statistical Analysis",
                "recommendation": (
                    f"Investigate the practical importance "
                    f"of the statistically significant result "
                    f"from {test_result.get('test_name', test_name)}."
                )
            })

    # --------------------------------------------------
    # 7. EXECUTIVE SUMMARY
    # --------------------------------------------------

    rows = dataset_overview.get("rows")
    columns = dataset_overview.get("columns")

    insight_count = len(key_insights)
    recommendation_count = len(recommendations)

    insight_label = (
        "finding" if insight_count == 1 else "findings"
    )

    recommendation_label = (
        "recommendation"
        if recommendation_count == 1
        else "recommendations"
    )

    executive_summary = (
        f"Analysis of {dataset_name} was completed. "
        f"The dataset contains {rows} rows and "
        f"{columns} columns. "
        f"The analysis identified {insight_count} key "
        f"{insight_label} and {recommendation_count} "
        f"{recommendation_label}."
    )

    # --------------------------------------------------
    # 8. DYNAMIC LIMITATIONS
    # --------------------------------------------------

    limitations = [
        "Findings are based only on the uploaded dataset.",
        "Recommendations should be reviewed using relevant "
        "business context."
    ]

    # Correlation limitation only when correlation
    # analysis actually produced correlation results.

    correlation_analysis_executed = (
        isinstance(correlation_analysis, dict)
        and (
            bool(correlation_analysis.get("strong_correlations"))
            or bool(correlation_analysis.get("correlations"))
            or bool(correlation_analysis.get("correlation_matrix"))
        )
    )

    if correlation_analysis_executed:

        limitations.append(
            "Correlation does not establish causation."
        )

    # Statistical limitation only when at least one
    # hypothesis test successfully produced a p-value.

    if successful_statistical_tests:

        limitations.append(
            "Statistical significance does not automatically "
            "indicate practical or business significance."
        )

    # Outlier limitation only when outlier analysis
    # returned actual results.

    if isinstance(outlier_analysis, dict) and outlier_analysis:

        limitations.append(
            "Potential outliers require investigation before "
            "deciding whether to remove them."
        )

    elif isinstance(outlier_analysis, list) and outlier_analysis:

        limitations.append(
            "Potential outliers require investigation before "
            "deciding whether to remove them."
        )

    # Trend limitations only when successful trend
    # analysis contains enough observed periods.

    if successful_trends:

        limitations.append(
            "Percentage changes in trend analysis compare the "
            "first and last observed periods and do not establish "
            "a sustained trend."
        )

        # Monthly totals limitation only for sum aggregation.

        has_monthly_totals = any(
            str(trend.get("aggregation", "")).lower() == "sum"
            for trend in successful_trends
        )

        if has_monthly_totals:

            limitations.append(
                "Monthly totals may be affected by the number "
                "of transactions in each month. Consider comparing "
                "per-transaction averages when appropriate."
            )

    # --------------------------------------------------
    # 9. EDA EXECUTION DETAILS
    # --------------------------------------------------

    eda_status = eda_results.get("status", "unknown")

    eda_execution_details = {
        "status": eda_status,
        "failed_sections": eda_results.get(
            "failed_sections", []
        ),
        "section_status": eda_results.get(
            "section_status", {}
        ),
        "errors": eda_results.get("errors", []),
        "error_details": eda_results.get(
            "error_details", {}
        )
    }

    # --------------------------------------------------
    # 10. BUILD STRUCTURED REPORT DATA
    # --------------------------------------------------

    report_data = {
        "title": "Autonomous AI Data Analyst Report",
        "dataset_name": dataset_name,
        "executive_summary": executive_summary,
        "dataset_overview": dataset_overview,
        "data_quality_findings": data_quality_findings,
        "eda": {
            "descriptive_statistics": descriptive_statistics,
            "correlation_analysis": correlation_analysis,
            "trend_analysis": trend_analysis,
            "categorical_analysis": categorical_analysis,
            "outlier_analysis": outlier_analysis,
            "execution_details": eda_execution_details
        },
        "statistical_analysis": statistical_tests,
        "key_insights": key_insights,
        "recommendations": recommendations,
        "limitations": limitations,
        "charts": charts
    }

    # --------------------------------------------------
    # 11. CHECK AGENT EXECUTION STATUS
    # --------------------------------------------------

    # Data Understanding is required.

    if data_understanding_results.get("status") != "success":

        errors.append(
            "Data Understanding Agent did not complete successfully."
        )

    # EDA success and partial_success are both usable.
    # Only a completely failed EDA is treated as a failure.

    if eda_status == "failed":

        errors.append(
            "EDA Agent failed to complete its analysis."
        )

    elif eda_status == "partial_success":

        failed_sections = eda_results.get(
            "failed_sections", []
        )

        errors.append(
            "EDA Agent completed partially. "
            f"Failed sections: {failed_sections}"
        )

    elif eda_status != "success":

        errors.append(
            f"EDA Agent returned an unexpected status: {eda_status}."
        )

    # Statistical analysis is optional.

    if statistical_analysis_requested:

        statistical_status = statistical_results.get(
            "status"
        )

        if statistical_status not in (
            "success",
            "skipped",
            "partial_success"
        ):

            errors.append(
                "Statistical Analysis Agent did not complete successfully."
            )

        elif statistical_status == "partial_success":

            errors.append(
                "Statistical Analysis Agent completed partially."
            )

    # --------------------------------------------------
    # 12. FINAL RESULT
    # --------------------------------------------------

    return {
        "agent": "Insights & Reporting Agent",
        "status": "partial_success" if errors else "success",
        "executive_summary": executive_summary,
        "dataset_overview": dataset_overview,
        "data_quality_findings": data_quality_findings,
        "key_insights": key_insights,
        "recommendations": recommendations,
        "limitations": limitations,
        "report_data": report_data,
        "errors": errors
    }


# ======================================================
# TESTING
# ======================================================

if __name__ == "__main__":

    from pprint import pprint

    from agents.data_understanding_agent import (
        run_data_understanding_agent
    )

    from agents.eda_agent import run_eda_agent

    from agents.statistical_analysis_agent import (
        run_statistical_analysis_agent
    )

    df = pd.read_csv(
        "evaluation/datasets/ecommerce_sales.csv"
    )

    print("\nRunning Data Understanding Agent...")
    data_results = run_data_understanding_agent(df)

    print("\nRunning EDA Agent...")
    eda_results = run_eda_agent(df)

    print("\nRunning Statistical Analysis Agent...")
    statistical_results = run_statistical_analysis_agent(df)

    print("\nRunning Insights & Reporting Agent...")

    final_results = run_insights_reporting_agent(
        data_understanding_results=data_results,
        eda_results=eda_results,
        statistical_results=statistical_results,
        dataset_name="ecommerce_sales.csv"
    )

    print("\nEXECUTIVE SUMMARY")
    print(final_results["executive_summary"])

    print("\nKEY INSIGHTS")
    pprint(final_results["key_insights"])

    print("\nRECOMMENDATIONS")
    pprint(final_results["recommendations"])

    print("\nLIMITATIONS")
    pprint(final_results["limitations"])

    print("\nREPORT DATA SECTIONS")
    print(list(final_results["report_data"].keys()))

    print("\nSTATUS")
    print(final_results["status"])

    print("\nERRORS")
    pprint(final_results["errors"])
