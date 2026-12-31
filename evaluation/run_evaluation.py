"""
InsightFlow evaluation runner.

Runs deterministic component checks, live supervisor-routing evaluations,
and an LLM-as-a-judge assessment of the generated analysis report.

Run from the repository root:
    python -m evaluation.run_evaluation
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import traceable

from agents.data_understanding_agent import run_data_understanding_agent
from agents.eda_agent import run_eda_agent
from agents.insights_reporting_agent import run_insights_reporting_agent
from agents.statistical_analysis_agent import run_statistical_analysis_agent
from agents.supervisor_agent import run_supervisor_agent
from backend.config import settings


ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "evaluation" / "datasets" / "ecommerce_sales.csv"
CASES_PATH = ROOT / "evaluation" / "evaluation_cases.json"
OUTPUT_DIR = ROOT / "evaluation" / "results"


def _check(name: str, condition: bool, detail: str) -> dict[str, Any]:
    return {
        "name": name,
        "passed": bool(condition),
        "detail": detail
    }


def run_component_evaluation(df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate agent outputs against independently computed dataset facts."""
    checks: list[dict[str, Any]] = []

    data_result = run_data_understanding_agent(df)
    profile = data_result.get("dataset_profile", {})
    quality = data_result.get("quality_report", {})

    checks.append(_check(
        "data_understanding_status",
        data_result.get("status") == "success",
        f"Agent status: {data_result.get('status')}"
    ))
    checks.append(_check(
        "dataset_shape",
        profile.get("rows") == len(df) and profile.get("columns") == len(df.columns),
        f"Expected {len(df)} rows x {len(df.columns)} columns; got "
        f"{profile.get('rows')} x {profile.get('columns')}."
    ))
    expected_duplicates = int(df.duplicated().sum())
    checks.append(_check(
        "duplicate_detection",
        quality.get("duplicate_rows") == expected_duplicates,
        f"Expected {expected_duplicates} duplicate rows; got "
        f"{quality.get('duplicate_rows')}."
    ))
    expected_missing_rows = int(df.isna().any(axis=1).sum())
    checks.append(_check(
        "missing_value_detection",
        quality.get("rows_with_missing_values") == expected_missing_rows,
        f"Expected {expected_missing_rows} rows containing missing values; got "
        f"{quality.get('rows_with_missing_values')}."
    ))

    eda_result = run_eda_agent(df)
    numerical_stats = eda_result.get("descriptive_statistics", {}).get(
        "numerical_statistics", {}
    )
    sales_stats = numerical_stats.get("sales", {})
    expected_sales_mean = float(df["sales"].mean()) if "sales" in df else None
    actual_sales_mean = sales_stats.get("mean")
    checks.append(_check(
        "eda_sales_mean",
        actual_sales_mean is not None
        and expected_sales_mean is not None
        and np.isclose(float(actual_sales_mean), expected_sales_mean, rtol=1e-6),
        f"Independent pandas mean={expected_sales_mean}; agent mean={actual_sales_mean}."
    ))
    corr_result = eda_result.get("correlations", {})
    pearson_matrix = corr_result.get("pearson_correlation", {})
    actual_corr = (
        pearson_matrix.get("quantity", {}).get("sales")
        if isinstance(pearson_matrix, dict) else None
    )
    expected_corr = (
        float(df["quantity"].corr(df["sales"]))
        if {"quantity", "sales"}.issubset(df.columns) else None
    )
    checks.append(_check(
        "eda_pearson_correlation",
        actual_corr is not None
        and expected_corr is not None
        and np.isclose(float(actual_corr), expected_corr, atol=1e-4),
        f"Independent Pearson r={expected_corr}; agent Pearson r={actual_corr}."
    ))
    checks.append(_check(
        "eda_visualizations",
        eda_result.get("status") in {"success", "partial_success"}
        and bool(eda_result.get("charts")),
        f"EDA status={eda_result.get('status')}; charts={list(eda_result.get('charts', {}).keys())}."
    ))

    statistical_result = run_statistical_analysis_agent(df, user_query="")
    hypothesis_tests = statistical_result.get("hypothesis_tests", {})
    pearson_test = hypothesis_tests.get("pearson_correlation", {})
    checks.append(_check(
        "statistical_agent_status",
        statistical_result.get("status") in {"success", "partial_success"},
        f"Agent status: {statistical_result.get('status')}."
    ))
    checks.append(_check(
        "pearson_test_result",
        pearson_test.get("status") == "success"
        and isinstance(pearson_test.get("p_value"), (int, float))
        and 0 <= pearson_test["p_value"] <= 1,
        f"Pearson test status={pearson_test.get('status')}; "
        f"p-value={pearson_test.get('p_value')}."
    ))

    insights_result = run_insights_reporting_agent(
        data_understanding_results=data_result,
        eda_results=eda_result,
        statistical_results=statistical_result,
        dataset_name=DATASET_PATH.name
    )
    checks.append(_check(
        "insights_report_generation",
        insights_result.get("status") == "success"
        and bool(insights_result.get("executive_summary"))
        and bool(insights_result.get("key_insights"))
        and bool(insights_result.get("recommendations")),
        f"Status={insights_result.get('status')}; "
        f"key insights={len(insights_result.get('key_insights', []))}; "
        f"recommendations={len(insights_result.get('recommendations', []))}."
    ))

    passed = sum(item["passed"] for item in checks)
    total = len(checks)
    return {
        "passed": passed,
        "total": total,
        "score": round(passed / total, 4) if total else 0.0,
        "checks": checks,
        "agent_outputs": {
            "data_understanding": data_result,
            "eda": eda_result,
            "statistical_analysis": statistical_result,
            "insights_reporting": insights_result
        }
    }


def run_supervisor_routing_evaluation(df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate live supervisor routing using a small labelled test set."""
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    results = []
    true_positive = false_positive = false_negative = 0

    for case in cases:
        response = run_supervisor_agent({
            "df": df,
            "user_query": case["query"]
        })
        predicted = set(response.get("requested_agents", []))
        expected = set(case["expected_agents"])
        tp = len(predicted & expected)
        fp = len(predicted - expected)
        fn = len(expected - predicted)
        true_positive += tp
        false_positive += fp
        false_negative += fn
        results.append({
            "case_id": case["id"],
            "query": case["query"],
            "expected_agents": sorted(expected),
            "predicted_agents": sorted(predicted),
            "execution_status": response.get("execution_status"),
            "passed": response.get("execution_status") == "planned" and predicted == expected,
            "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
            "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
            "errors": response.get("errors", [])
        })

    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "cases": results,
        "exact_match_accuracy": round(
            sum(item["passed"] for item in results) / len(results), 4
        ) if results else 0.0,
        "micro_precision": round(precision, 4),
        "micro_recall": round(recall, 4),
        "micro_f1": round(f1, 4)
    }


def _parse_json_response(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("LLM judge did not return a JSON object.")
    parsed = json.loads(match.group())
    if not isinstance(parsed, dict):
        raise ValueError("LLM judge response must be a JSON object.")
    return parsed


def run_llm_judge(report_result: dict[str, Any]) -> dict[str, Any]:
    """Score generated report quality using Gemini as an LLM judge."""
    report = {
        "executive_summary": report_result.get("executive_summary", ""),
        "key_insights": report_result.get("key_insights", [])[:12],
        "recommendations": report_result.get("recommendations", [])[:12],
        "limitations": report_result.get("limitations", [])[:8]
    }
    prompt = f"""
You are an impartial evaluator assessing an AI-generated data analysis report.
Score each dimension from 1 (poor) to 5 (excellent), based only on the supplied report.
Do not reward confident wording without supporting evidence. Do not assume facts
that are not present in the report.

Dimensions:
- correctness: statements appear numerically and logically consistent with supplied findings.
- relevance: findings address the purpose of analysing the dataset.
- evidence_grounding: claims are supported by concrete data or analysis outputs.
- completeness: the summary covers important findings and useful recommendations.
- actionability: recommendations are specific and reasonably connected to findings.

Return ONLY JSON with this schema:
{{
  "scores": {{
    "correctness": 1,
    "relevance": 1,
    "evidence_grounding": 1,
    "completeness": 1,
    "actionability": 1
  }},
  "overall_score": 1,
  "strengths": ["short observation"],
  "improvements": ["short observation"],
  "reasoning": "brief explanation"
}}

REPORT:
{json.dumps(report, default=str, ensure_ascii=False)}
"""
    llm = ChatGoogleGenerativeAI(
        model=settings.gemini_model,
        google_api_key=settings.gemini_api_key,
        temperature=0,
        timeout=45,
        max_retries=2
    )
    response = llm.invoke(prompt)
    content = response.content
    if isinstance(content, list):
        content = "\n".join(
            item.get("text", "") if isinstance(item, dict) else str(item)
            for item in content
        )
    return _parse_json_response(str(content))


def _write_markdown(results: dict[str, Any]) -> str:
    component = results["component_evaluation"]
    routing = results["supervisor_routing_evaluation"]
    judge = results.get("llm_judge_evaluation", {})
    lines = [
        "# InsightFlow Evaluation Report",
        "",
        f"- Generated: {results['generated_at']}",
        f"- Dataset: `{results['dataset']}` ({results['dataset_rows']} rows, {results['dataset_columns']} columns)",
        f"- Component evaluation: **{component['passed']}/{component['total']} passed ({component['score']:.1%})**",
        f"- Supervisor exact-match routing accuracy: **{routing['exact_match_accuracy']:.1%}**",
        f"- Supervisor micro precision / recall / F1: **{routing['micro_precision']:.1%} / {routing['micro_recall']:.1%} / {routing['micro_f1']:.1%}**",
        "",
        "## Component checks",
        "",
        "| Check | Result | Details |",
        "|---|---|---|"
    ]
    for check in component["checks"]:
        result = "PASS" if check["passed"] else "FAIL"
        detail = str(check["detail"]).replace("|", "\\|")
        lines.append(f"| {check['name']} | {result} | {detail} |")
    lines += ["", "## Supervisor routing cases", "", "| Case | Expected agents | Predicted agents | Result |", "|---|---|---|---|"]
    for case in routing["cases"]:
        result = "PASS" if case["passed"] else "REVIEW"
        lines.append(
            f"| {case['case_id']} | {', '.join(case['expected_agents'])} | "
            f"{', '.join(case['predicted_agents'])} | {result} |"
        )
    lines += ["", "## LLM-as-a-Judge"]
    if judge.get("scores"):
        lines.append("")
        lines.append(f"- Overall score: **{judge.get('overall_score', 'N/A')}/5**")
        for name, score in judge["scores"].items():
            lines.append(f"- {name.replace('_', ' ').title()}: {score}/5")
        lines.append("")
        lines.append(f"Reasoning: {judge.get('reasoning', '')}")
        lines.append("")
        lines.append("Strengths:")
        lines.extend(f"- {item}" for item in judge.get("strengths", []))
        lines.append("Improvements:")
        lines.extend(f"- {item}" for item in judge.get("improvements", []))
    else:
        lines += ["", "LLM judge was not completed: " + str(judge.get("error", "not run"))]
    lines += [
        "",
        "## Evaluation notes",
        "",
        "- Component checks compare agent outputs with independently calculated pandas values and structural expectations.",
        "- Supervisor routing is evaluated against a small, manually labelled query set; precision, recall and F1 are reported.",
        "- Gemini LLM-as-a-Judge provides rubric-based quality scores. These are model-judged estimates, not ground-truth labels.",
        "- This is a lightweight portfolio evaluation, not a production benchmark.",
        ""
    ]
    return "\n".join(lines)


@traceable(name="InsightFlow Evaluation", tags=["insightflow", "evaluation"])
def evaluate_project(include_llm_judge: bool = True) -> dict[str, Any]:
    """Run the complete evaluation and save machine-readable and human-readable reports."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)
    component = run_component_evaluation(df)
    routing = run_supervisor_routing_evaluation(df)

    judge_result: dict[str, Any]
    try:
        judge_result = (
            run_llm_judge(component["agent_outputs"]["insights_reporting"])
            if include_llm_judge else {"skipped": True}
        )
    except Exception as error:
        judge_result = {"error": str(error)}

    # Exclude raw agent outputs (including charts) from the persisted report.
    component_summary = {
        key: value for key, value in component.items()
        if key != "agent_outputs"
    }
    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": DATASET_PATH.name,
        "dataset_rows": int(df.shape[0]),
        "dataset_columns": int(df.shape[1]),
        "component_evaluation": component_summary,
        "supervisor_routing_evaluation": routing,
        "llm_judge_evaluation": judge_result
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "evaluation_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8"
    )
    (OUTPUT_DIR / "evaluation_report.md").write_text(
        _write_markdown(results),
        encoding="utf-8"
    )
    return results


def main() -> None:
    results = evaluate_project(include_llm_judge=True)
    component = results["component_evaluation"]
    routing = results["supervisor_routing_evaluation"]
    judge = results.get("llm_judge_evaluation", {})
    print("\n========== INSIGHTFLOW EVALUATION ==========")
    print(f"Component checks: {component['passed']}/{component['total']} ({component['score']:.1%})")
    print(f"Supervisor routing exact match: {routing['exact_match_accuracy']:.1%}")
    print(f"Supervisor micro F1: {routing['micro_f1']:.1%}")
    if judge.get("overall_score") is not None:
        print(f"LLM judge overall: {judge['overall_score']}/5")
    elif judge.get("error"):
        print(f"LLM judge warning: {judge['error']}")
    print(f"Reports saved to: {OUTPUT_DIR}")
    print("============================================\n")


if __name__ == "__main__":
    main()
