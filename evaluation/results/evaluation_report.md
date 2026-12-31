# InsightFlow Evaluation Report

- Generated: 2026-12-30T16:50:55.163691+00:00
- Dataset: `ecommerce_sales.csv` (300 rows, 12 columns)
- Component evaluation: **10/10 passed (100.0%)**
- Supervisor exact-match routing accuracy: **100.0%**
- Supervisor micro precision / recall / F1: **100.0% / 100.0% / 100.0%**

## Component checks

| Check | Result | Details |
|---|---|---|
| data_understanding_status | PASS | Agent status: success |
| dataset_shape | PASS | Expected 300 rows x 12 columns; got 300 x 12. |
| duplicate_detection | PASS | Expected 6 duplicate rows; got 6. |
| missing_value_detection | PASS | Expected 17 rows containing missing values; got 17. |
| eda_sales_mean | PASS | Independent pandas mean=6319.293299999999; agent mean=6319.293299999999. |
| eda_pearson_correlation | PASS | Independent Pearson r=0.7919428422519024; agent Pearson r=0.7919. |
| eda_visualizations | PASS | EDA status=success; charts=['histogram', 'bar', 'scatter', 'heatmap']. |
| statistical_agent_status | PASS | Agent status: success. |
| pearson_test_result | PASS | Pearson test status=success; p-value=8.306779579868005e-66. |
| insights_report_generation | PASS | Status=success; key insights=8; recommendations=11. |

## Supervisor routing cases

| Case | Expected agents | Predicted agents | Result |
|---|---|---|---|
| routing_data_quality | data_understanding, insights_reporting | data_understanding, insights_reporting | PASS |
| routing_eda | data_understanding, eda, insights_reporting | data_understanding, eda, insights_reporting | PASS |
| routing_statistics | data_understanding, insights_reporting, statistical_analysis | data_understanding, insights_reporting, statistical_analysis | PASS |
| routing_comprehensive | data_understanding, eda, insights_reporting, statistical_analysis | data_understanding, eda, insights_reporting, statistical_analysis | PASS |
| routing_dataset_profile | data_understanding, insights_reporting | data_understanding, insights_reporting | PASS |
| routing_missing_values | data_understanding, insights_reporting | data_understanding, insights_reporting | PASS |
| routing_duplicates | data_understanding, insights_reporting | data_understanding, insights_reporting | PASS |
| routing_outliers | data_understanding, eda, insights_reporting | data_understanding, eda, insights_reporting | PASS |
| routing_sales_distribution | data_understanding, eda, insights_reporting | data_understanding, eda, insights_reporting | PASS |
| routing_category_comparison | data_understanding, eda, insights_reporting | data_understanding, eda, insights_reporting | PASS |
| routing_correlation_visualization | data_understanding, eda, insights_reporting | data_understanding, eda, insights_reporting | PASS |
| routing_scatter_analysis | data_understanding, eda, insights_reporting | data_understanding, eda, insights_reporting | PASS |
| routing_pearson_test | data_understanding, insights_reporting, statistical_analysis | data_understanding, insights_reporting, statistical_analysis | PASS |
| routing_hypothesis_testing | data_understanding, insights_reporting, statistical_analysis | data_understanding, insights_reporting, statistical_analysis | PASS |
| routing_statistical_significance | data_understanding, eda, insights_reporting, statistical_analysis | data_understanding, eda, insights_reporting, statistical_analysis | PASS |

## LLM-as-a-Judge

- Overall score: **4.4/5**
- Correctness: 5/5
- Relevance: 5/5
- Evidence Grounding: 5/5
- Completeness: 4/5
- Actionability: 3/5

Reasoning: The report correctly extracts statistical findings and trends from the dataset with accurate evidence matching. Relevance and correctness are high. Completeness and actionability are slightly lower because the recommendations heavily emphasize basic data hygiene (e.g., investigating missing values) rather than deriving business strategies from the positive sales trends and correlations identified.

Strengths:
- Clear numerical evidence provided for correlation and trend endpoints.
- Good inclusion of methodological cautions (e.g., Pearson vs. Spearman differences).
Improvements:
- Many recommendations are generic data-quality housekeeping steps rather than business-focused actions.
- Missing text content for the recommendations section outside of the JSON representation (implied by the schema).

## Evaluation notes

- Component checks compare agent outputs with independently calculated pandas values and structural expectations.
- Supervisor routing is evaluated against a small, manually labelled query set; precision, recall and F1 are reported.
- Gemini LLM-as-a-Judge provides rubric-based quality scores. These are model-judged estimates, not ground-truth labels.
- This is a lightweight portfolio evaluation, not a production benchmark.
