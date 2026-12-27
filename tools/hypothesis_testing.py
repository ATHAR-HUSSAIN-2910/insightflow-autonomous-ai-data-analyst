
import pandas as pd
from scipy import stats


def run_hypothesis_test(
    df: pd.DataFrame,
    test_type: str,
    column_1: str,
    column_2: str | None = None,
    group_column: str | None = None,
    alpha: float = 0.05
) -> dict:

    # Validate significance level
    if not 0 < alpha < 1:
        return {
            "status": "error",
            "message": "Alpha must be between 0 and 1."
        }

    # Validate first column
    if column_1 not in df.columns:
        return {
            "status": "error",
            "message": f"Column '{column_1}' not found."
        }

    test_type = test_type.lower().strip()

    try:

        group_summary = {}
        assumption_checks = {}

        # --------------------------------------------------
        # 1. INDEPENDENT T-TEST (WELCH'S T-TEST)
        # --------------------------------------------------

        if test_type == "independent_t_test":

            if group_column is None or group_column not in df.columns:
                return {
                    "status": "error",
                    "message": "A valid group_column is required."
                }

            if not pd.api.types.is_numeric_dtype(df[column_1]):
                return {
                    "status": "error",
                    "message": "The tested column must be numerical."
                }

            groups = (
                df[[column_1, group_column]]
                .dropna()
                .groupby(group_column)[column_1]
            )

            if len(groups) != 2:
                return {
                    "status": "error",
                    "message": "Exactly two independent groups are required."
                }

            group_names = list(groups.groups.keys())

            group_a = groups.get_group(group_names[0])
            group_b = groups.get_group(group_names[1])

            if len(group_a) < 2 or len(group_b) < 2:
                return {
                    "status": "error",
                    "message": "Each group needs at least two observations."
                }

            statistic, p_value = stats.ttest_ind(
                group_a,
                group_b,
                equal_var=False
            )

            test_name = "Welch's Independent Samples T-test"

            null_hypothesis = (
                "The two population means are equal."
            )

            alternative_hypothesis = (
                "The two population means are different."
            )

            group_summary = {
                str(group_names[0]): {
                    "count": int(len(group_a)),
                    "mean": float(group_a.mean())
                },
                str(group_names[1]): {
                    "count": int(len(group_b)),
                    "mean": float(group_b.mean())
                }
            }

        # --------------------------------------------------
        # 2. ONE-WAY ANOVA
        # --------------------------------------------------

        elif test_type == "one_way_anova":

            if group_column is None or group_column not in df.columns:
                return {
                    "status": "error",
                    "message": "A valid group_column is required."
                }

            if not pd.api.types.is_numeric_dtype(df[column_1]):
                return {
                    "status": "error",
                    "message": "The tested column must be numerical."
                }

            groups = (
                df[[column_1, group_column]]
                .dropna()
                .groupby(group_column)[column_1]
            )

            if len(groups) < 3:
                return {
                    "status": "error",
                    "message": "At least three independent groups are required."
                }

            group_values = [
                group.to_numpy()
                for _, group in groups
            ]

            if any(len(group) < 2 for group in group_values):
                return {
                    "status": "error",
                    "message": "Each group needs at least two observations."
                }

            statistic, p_value = stats.f_oneway(*group_values)

            test_name = "One-way ANOVA"

            null_hypothesis = (
                "All group population means are equal."
            )

            alternative_hypothesis = (
                "At least one group population mean is different."
            )

            group_summary = {
                str(name): {
                    "count": int(len(group)),
                    "mean": float(group.mean())
                }
                for name, group in groups
            }

        # --------------------------------------------------
        # 3. CHI-SQUARE TEST OF INDEPENDENCE
        # --------------------------------------------------

        elif test_type == "chi_square":

            if column_2 is None or column_2 not in df.columns:
                return {
                    "status": "error",
                    "message": "A valid second categorical column is required."
                }

            contingency_table = pd.crosstab(
                df[column_1],
                df[column_2]
            )

            if (
                contingency_table.shape[0] < 2
                or contingency_table.shape[1] < 2
            ):
                return {
                    "status": "error",
                    "message": (
                        "Both columns must contain at least two categories."
                    )
                }

            statistic, p_value, degrees_of_freedom, expected = (
                stats.chi2_contingency(contingency_table)
            )

            # Check expected-frequency assumptions
            expected_values = expected.flatten()

            cells_below_5 = int(
                (expected_values < 5).sum()
            )

            total_cells = len(expected_values)

            percentage_below_5 = round(
                cells_below_5 / total_cells * 100,
                2
            )

            minimum_expected_frequency = float(
                expected_values.min()
            )

            assumptions_satisfied = (
                minimum_expected_frequency >= 1
                and percentage_below_5 <= 20
            )

            assumption_checks = {
                "cells_below_5": cells_below_5,
                "total_cells": total_cells,
                "percentage_below_5": percentage_below_5,
                "minimum_expected_frequency": round(
                    minimum_expected_frequency, 2
                ),
                "assumptions_satisfied": assumptions_satisfied
            }

            test_name = "Chi-square Test of Independence"

            null_hypothesis = (
                "The two categorical variables are independent."
            )

            alternative_hypothesis = (
                "The two categorical variables are associated."
            )

            group_summary = {
                "degrees_of_freedom": int(degrees_of_freedom),
                "expected_frequencies": expected.tolist(),
                "contingency_table": contingency_table.to_dict()
            }

        # --------------------------------------------------
        # 4. PEARSON CORRELATION SIGNIFICANCE TEST
        # --------------------------------------------------

        elif test_type == "pearson_correlation":

            if column_2 is None or column_2 not in df.columns:
                return {
                    "status": "error",
                    "message": "A valid second numerical column is required."
                }

            if (
                not pd.api.types.is_numeric_dtype(df[column_1])
                or not pd.api.types.is_numeric_dtype(df[column_2])
            ):
                return {
                    "status": "error",
                    "message": "Both columns must be numerical."
                }

            valid_data = df[
                [column_1, column_2]
            ].dropna()

            if len(valid_data) < 3:
                return {
                    "status": "error",
                    "message": "At least three valid observations are required."
                }

            if (
                valid_data[column_1].nunique() < 2
                or valid_data[column_2].nunique() < 2
            ):
                return {
                    "status": "error",
                    "message": "Both columns must contain varying values."
                }

            statistic, p_value = stats.pearsonr(
                valid_data[column_1],
                valid_data[column_2]
            )

            test_name = "Pearson Correlation Significance Test"

            null_hypothesis = (
                "The population linear correlation is zero."
            )

            alternative_hypothesis = (
                "The population linear correlation is not zero."
            )

            group_summary = {
                "observations": int(len(valid_data)),
                "correlation": float(statistic)
            }

        # --------------------------------------------------
        # INVALID TEST TYPE
        # --------------------------------------------------

        else:
            return {
                "status": "error",
                "message": "Unsupported test type."
            }

        # --------------------------------------------------
        # VALIDATE STATISTICAL RESULT
        # --------------------------------------------------

        if pd.isna(statistic) or pd.isna(p_value):
            return {
                "status": "insufficient_data",
                "message": (
                    "The test could not produce a valid statistical result."
                )
            }

        # --------------------------------------------------
        # INTERPRETATION
        # --------------------------------------------------

        if p_value < alpha:

            decision = "Reject the null hypothesis."

            interpretation = (
                "The result is statistically significant "
                "at the selected significance level."
            )

        else:

            decision = "Fail to reject the null hypothesis."

            interpretation = (
                "There is insufficient statistical evidence "
                "to reject the null hypothesis."
            )

        # --------------------------------------------------
        # FINAL RESULT
        # --------------------------------------------------

        return {
            "status": "success",
            "test_name": test_name,
            "null_hypothesis": null_hypothesis,
            "alternative_hypothesis": alternative_hypothesis,
            "test_statistic": float(statistic),
            "p_value": float(p_value),
            "significance_level": alpha,
            "decision": decision,
            "interpretation": interpretation,
            "group_summary": group_summary,
            "assumption_checks": assumption_checks
        }

    except (ValueError, TypeError, ZeroDivisionError) as error:

        return {
            "status": "error",
            "message": str(error)
        }


# ==========================================================
# TESTING
# ==========================================================

if __name__ == "__main__":

    df = pd.read_csv(
        "evaluation/datasets/ecommerce_sales.csv"
    )

    # Temporary copy for label normalization
    clean_df = df.copy()

    clean_df["city"] = (
        clean_df["city"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    clean_df["category"] = (
        clean_df["category"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # TEST 1: Independent T-test
    two_city_df = clean_df[
        clean_df["city"].isin(["hyderabad", "mumbai"])
    ]

    result_1 = run_hypothesis_test(
        two_city_df,
        test_type="independent_t_test",
        column_1="sales",
        group_column="city"
    )

    # TEST 2: One-way ANOVA
    result_2 = run_hypothesis_test(
        clean_df,
        test_type="one_way_anova",
        column_1="sales",
        group_column="category"
    )

    # TEST 3: Chi-square
    result_3 = run_hypothesis_test(
        clean_df,
        test_type="chi_square",
        column_1="category",
        column_2="payment_method"
    )

    # TEST 4: Pearson Correlation
    result_4 = run_hypothesis_test(
        clean_df,
        test_type="pearson_correlation",
        column_1="quantity",
        column_2="sales"
    )

    from pprint import pprint

    print("\nTEST 1: INDEPENDENT T-TEST")
    pprint(result_1)

    print("\nTEST 2: ONE-WAY ANOVA")
    pprint(result_2)

    print("\nTEST 3: CHI-SQUARE")
    pprint(result_3)

    print("\nTEST 4: PEARSON CORRELATION")
    pprint(result_4)
