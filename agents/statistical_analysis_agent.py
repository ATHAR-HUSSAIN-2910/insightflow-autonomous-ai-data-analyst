
import json
import re

import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI

from backend.config import settings
from tools.correlation import analyse_correlations
from tools.hypothesis_testing import run_hypothesis_test


llm = ChatGoogleGenerativeAI(
    model=settings.gemini_model,
    google_api_key=settings.gemini_api_key,
    temperature=0,
    timeout=30,
    max_retries=2
)


def extract_response_text(content) -> str:
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, dict) and item.get("text"):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)

        return "\n".join(parts)

    return str(content)


def extract_test_parameters(
    df: pd.DataFrame,
    user_query: str
) -> dict:

    prompt = f"""
You are a statistical analysis planner.

Select the appropriate analysis using ONLY these options:

1. correlation
   - Two numerical columns.
   - Pearson correlation.

2. group_comparison
   - One numerical column and one categorical column.
   - Welch's t-test for exactly two groups.
   - One-way ANOVA for three or more groups.

3. chi_square
   - Two categorical columns.

4. unsupported
   - No supported statistical test is requested.

DATASET:
Columns: {list(df.columns)}

Numerical columns:
{df.select_dtypes(include="number").columns.tolist()}

Categorical columns:
{df.select_dtypes(include=["object", "string", "category"]).columns.tolist()}

USER QUESTION:
{user_query}

Return ONLY valid JSON:

{{
    "analysis_type": "correlation | group_comparison | chi_square | unsupported",
    "column_1": null,
    "column_2": null,
    "group_column": null,
    "alpha": 0.05,
    "reason": "Short explanation"
}}

RULES:
- Use actual column names only.
- For correlation, provide two numerical columns.
- For group_comparison, column_1 is numerical and group_column is categorical.
- For chi_square, both columns must be categorical.
- Extract alpha if specified; otherwise use 0.05.
- Never invent column names.
- Never select an unrelated test.
"""

    response = llm.invoke(prompt)
    response_text = extract_response_text(response.content)

    match = re.search(r"\{.*\}", response_text, re.DOTALL)

    if not match:
        raise ValueError(
            "Gemini did not return valid statistical analysis parameters."
        )

    parameters = json.loads(match.group())

    if not isinstance(parameters, dict):
        raise ValueError("Invalid statistical analysis parameters.")

    return parameters


def run_automatic_pearson_test(
    df: pd.DataFrame,
    correlation_results: dict
) -> dict:

    numerical_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    if len(numerical_columns) < 2:
        return {}

    strong_pairs = []

    if isinstance(correlation_results, dict):
        strong_pairs = correlation_results.get(
            "strong_correlations", []
        )

    if strong_pairs:
        column_1 = strong_pairs[0]["column_1"]
        column_2 = strong_pairs[0]["column_2"]
    else:
        column_1 = numerical_columns[0]
        column_2 = numerical_columns[1]

    return run_hypothesis_test(
        df=df,
        test_type="pearson_correlation",
        column_1=column_1,
        column_2=column_2
    )


def run_statistical_analysis_agent(
    df: pd.DataFrame,
    user_query: str = ""
) -> dict:

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    results = {
        "agent": "Statistical Analysis Agent",
        "status": "success",
        "correlation_analysis": None,
        "hypothesis_tests": {},
        "query_analysis": {},
        "errors": []
    }

    # --------------------------------------------------
    # 1. GENERAL CORRELATION ANALYSIS
    # --------------------------------------------------

    try:
        results["correlation_analysis"] = analyse_correlations(df)

        if results["correlation_analysis"].get("status") != "success":
            results["errors"].append({
                "tool": "correlation_analysis",
                "message": "Correlation analysis could not complete successfully."
            })

    except Exception as error:
        results["errors"].append({
            "tool": "correlation_analysis",
            "message": str(error)
        })

    # --------------------------------------------------
    # 2. BACKWARD-COMPATIBLE AUTOMATIC PEARSON TEST
    # --------------------------------------------------

    if not user_query or not user_query.strip():

        try:
            pearson_result = run_automatic_pearson_test(
                df,
                results["correlation_analysis"] or {}
            )

            if pearson_result:
                results["hypothesis_tests"]["pearson_correlation"] = (
                    pearson_result
                )

                if pearson_result.get("status") != "success":
                    results["errors"].append({
                        "tool": "pearson_correlation",
                        "message": pearson_result.get(
                            "message",
                            "Pearson correlation test failed."
                        )
                    })

        except Exception as error:
            results["errors"].append({
                "tool": "pearson_correlation",
                "message": str(error)
            })

        results["query_analysis"] = {
            "status": "skipped",
            "message": (
                "No user question was provided. "
                "General correlation and automatic Pearson analysis were retained."
            )
        }

        if results["errors"]:
            results["status"] = "partial_success"

        if (
            results["correlation_analysis"] is None
            and not results["hypothesis_tests"]
        ):
            results["status"] = "failed"

        return results

    # --------------------------------------------------
    # 3. QUESTION-DRIVEN STATISTICAL ANALYSIS
    # --------------------------------------------------

    try:
        parameters = extract_test_parameters(df, user_query)

        analysis_type = str(
            parameters.get("analysis_type", "unsupported")
        ).lower().strip()

        alpha = parameters.get("alpha", 0.05)

        try:
            alpha = float(alpha)
        except (TypeError, ValueError):
            alpha = 0.05

        if not 0 < alpha < 1:
            alpha = 0.05

        column_1 = parameters.get("column_1")
        column_2 = parameters.get("column_2")
        group_column = parameters.get("group_column")

        results["query_analysis"] = {
            "status": "success",
            "analysis_type": analysis_type,
            "column_1": column_1,
            "column_2": column_2,
            "group_column": group_column,
            "significance_level": alpha,
            "reason": parameters.get("reason", "")
        }

        # --------------------------------------------------
        # UNSUPPORTED REQUEST
        # --------------------------------------------------

        if analysis_type == "unsupported":

            results["query_analysis"]["status"] = "unsupported"

            results["query_analysis"]["message"] = (
                "The question does not request a statistical test "
                "supported by this application."
            )

        # --------------------------------------------------
        # PEARSON CORRELATION
        # --------------------------------------------------

        elif analysis_type == "correlation":

            if (
                column_1 not in df.columns
                or column_2 not in df.columns
            ):
                raise ValueError(
                    "The requested correlation columns were not found."
                )

            if (
                not pd.api.types.is_numeric_dtype(df[column_1])
                or not pd.api.types.is_numeric_dtype(df[column_2])
            ):
                raise ValueError(
                    "Pearson correlation requires two numerical columns."
                )

            test_result = run_hypothesis_test(
                df=df,
                test_type="pearson_correlation",
                column_1=column_1,
                column_2=column_2,
                alpha=alpha
            )

            results["hypothesis_tests"]["pearson_correlation"] = test_result

        # --------------------------------------------------
        # GROUP COMPARISON
        # --------------------------------------------------

        elif analysis_type == "group_comparison":

            if column_1 not in df.columns:
                raise ValueError(
                    f"Numerical column '{column_1}' was not found."
                )

            if group_column not in df.columns:
                raise ValueError(
                    f"Grouping column '{group_column}' was not found."
                )

            if not pd.api.types.is_numeric_dtype(df[column_1]):
                raise ValueError(
                    "Group comparison requires a numerical target column."
                )

            categorical_columns = df.select_dtypes(
                include=["object", "string", "category"]
            ).columns.tolist()

            if group_column not in categorical_columns:
                raise ValueError(
                    "Group comparison requires a categorical grouping column."
                )

            valid_data = df[
                [column_1, group_column]
            ].dropna()

            group_count = valid_data[group_column].nunique()

            if group_count == 2:
                test_type = "independent_t_test"
                test_key = "independent_t_test"

            elif group_count >= 3:
                test_type = "one_way_anova"
                test_key = "one_way_anova"

            else:
                raise ValueError(
                    "At least two valid groups are required for comparison."
                )

            test_result = run_hypothesis_test(
                df=valid_data,
                test_type=test_type,
                column_1=column_1,
                group_column=group_column,
                alpha=alpha
            )

            results["hypothesis_tests"][test_key] = test_result

        # --------------------------------------------------
        # CHI-SQUARE TEST
        # --------------------------------------------------

        elif analysis_type == "chi_square":

            if (
                column_1 not in df.columns
                or column_2 not in df.columns
            ):
                raise ValueError(
                    "The requested categorical columns were not found."
                )

            categorical_columns = df.select_dtypes(
                include=["object", "string", "category"]
            ).columns.tolist()

            if (
                column_1 not in categorical_columns
                or column_2 not in categorical_columns
            ):
                raise ValueError(
                    "Chi-square requires two categorical columns."
                )

            valid_data = df[
                [column_1, column_2]
            ].dropna()

            test_result = run_hypothesis_test(
                df=valid_data,
                test_type="chi_square",
                column_1=column_1,
                column_2=column_2,
                alpha=alpha
            )

            results["hypothesis_tests"]["chi_square"] = test_result

        else:
            raise ValueError(
                f"Unsupported analysis type returned: {analysis_type}"
            )

        # --------------------------------------------------
        # 4. CHECK TEST RESULT
        # --------------------------------------------------

        for test_name, test_result in results["hypothesis_tests"].items():

            if test_result.get("status") != "success":
                results["errors"].append({
                    "tool": test_name,
                    "message": test_result.get(
                        "message",
                        "The requested statistical test could not complete."
                    )
                })

    except Exception as error:

        results["query_analysis"] = {
            "status": "error",
            "message": str(error)
        }

        results["errors"].append({
            "tool": "question_driven_statistical_analysis",
            "message": str(error)
        })

    # --------------------------------------------------
    # 5. FINAL STATUS
    # --------------------------------------------------

    if results["errors"]:
        results["status"] = "partial_success"

    if (
        results["correlation_analysis"] is None
        and not results["hypothesis_tests"]
    ):
        results["status"] = "failed"

    return results


if __name__ == "__main__":

    from pprint import pprint

    df = pd.read_csv(
        "evaluation/datasets/ecommerce_sales.csv"
    )

    query = (
        "Test whether there is a statistically significant "
        "difference in average sales across payment_method groups "
        "at alpha = 0.05."
    )

    result = run_statistical_analysis_agent(
        df=df,
        user_query=query
    )

    pprint(result)
