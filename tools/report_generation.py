
import os
import math
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)


# ======================================================
# FORMATTING HELPERS
# ======================================================

def format_value(value):

    if value is None:
        return "N/A"

    if isinstance(value, bool):
        return "Yes" if value else "No"

    if isinstance(value, (int, float)):

        numeric_value = float(value)

        if not math.isfinite(numeric_value):
            return "N/A"

        if 0 < abs(numeric_value) < 0.0001:
            return f"{numeric_value:.3e}"

        return f"{numeric_value:,.4f}".rstrip("0").rstrip(".")

    return str(value)


def format_period(value):

    if value is None:
        return "N/A"

    try:
        parsed_date = datetime.fromisoformat(
            str(value).replace("Z", "+00:00")
        )

        return parsed_date.strftime("%b %Y")

    except (ValueError, TypeError):
        return str(value)


def safe_text(value):
    return escape(str(value))


def add_heading(story, text, styles):

    story.append(Spacer(1, 8))

    story.append(
        Paragraph(
            safe_text(text),
            styles["SectionHeading"]
        )
    )

    story.append(Spacer(1, 5))


def add_paragraph(story, text, styles):

    if text is not None and str(text).strip():

        story.append(
            Paragraph(
                safe_text(text),
                styles["BodyTextCustom"]
            )
        )

        story.append(Spacer(1, 5))


def add_bullet_list(story, items, styles, limit=10):

    if not isinstance(items, list):
        return

    displayed_items = [
        item for item in items
        if item is not None and str(item).strip()
    ][:limit]

    for item in displayed_items:

        if isinstance(item, dict):

            item = item.get(
                "recommendation",
                item.get("finding", str(item))
            )

        story.append(
            Paragraph(
                f"&bull; {safe_text(item)}",
                styles["BodyTextCustom"]
            )
        )

        story.append(Spacer(1, 3))

    if len(items) > limit:

        add_paragraph(
            story,
            f"{len(items) - limit} additional items omitted for readability.",
            styles
        )


def add_table(story, headers, rows, styles):

    if not rows:
        return

    table_data = [
        [
            Paragraph(
                f"<b>{safe_text(header)}</b>",
                styles["TableText"]
            )
            for header in headers
        ]
    ]

    for row in rows:

        table_data.append([
            Paragraph(
                safe_text(value),
                styles["TableText"]
            )
            for value in row
        ])

    table = Table(
        table_data,
        repeatRows=1,
        hAlign="LEFT"
    )

    table.setStyle(TableStyle([
        (
            "BACKGROUND",
            (0, 0),
            (-1, 0),
            colors.HexColor("#E8EEF5")
        ),
        (
            "TEXTCOLOR",
            (0, 0),
            (-1, 0),
            colors.HexColor("#1F2937")
        ),
        (
            "GRID",
            (0, 0),
            (-1, -1),
            0.4,
            colors.HexColor("#D1D5DB")
        ),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))

    story.append(table)
    story.append(Spacer(1, 8))


# ======================================================
# DATASET OVERVIEW
# ======================================================

def add_dataset_overview(story, overview, styles):

    if not isinstance(overview, dict):
        return

    rows = [
        ["Dataset", overview.get("dataset_name", "N/A")],
        ["Total Rows", format_value(overview.get("rows"))],
        ["Total Columns", format_value(overview.get("columns"))],
        [
            "Numerical Columns",
            str(len(overview.get("numerical_columns", [])))
        ],
        [
            "Categorical Columns",
            str(len(overview.get("categorical_columns", [])))
        ]
    ]

    add_table(
        story,
        ["Dataset Metric", "Value"],
        rows,
        styles
    )

    numerical = overview.get("numerical_columns", [])
    categorical = overview.get("categorical_columns", [])

    if numerical:

        add_paragraph(
            story,
            "Numerical columns: " + ", ".join(map(str, numerical)),
            styles
        )

    if categorical:

        add_paragraph(
            story,
            "Categorical columns: " + ", ".join(map(str, categorical)),
            styles
        )


# ======================================================
# DATA QUALITY
# ======================================================

def add_quality_findings(story, quality, styles):

    if not isinstance(quality, dict):
        return

    missing = quality.get("missing_values", {})

    if isinstance(missing, dict):

        missing_rows = [
            [column, format_value(count)]
            for column, count in missing.items()
            if isinstance(count, (int, float)) and count > 0
        ]

        if missing_rows:

            add_paragraph(
                story,
                "Columns containing missing values:",
                styles
            )

            add_table(
                story,
                ["Column", "Missing Values"],
                missing_rows,
                styles
            )

        else:

            add_paragraph(
                story,
                "No missing values were detected.",
                styles
            )

    duplicate_rows = quality.get("duplicate_rows")

    if isinstance(duplicate_rows, dict):

        duplicate_count = duplicate_rows.get(
            "count",
            duplicate_rows.get("duplicate_count", 0)
        )

    else:
        duplicate_count = duplicate_rows

    add_paragraph(
        story,
        f"Duplicate rows: {format_value(duplicate_count)}",
        styles
    )

    constant_columns = quality.get("constant_columns", [])

    if constant_columns:

        add_paragraph(
            story,
            "Constant columns: " + ", ".join(map(str, constant_columns)),
            styles
        )

    inconsistent = quality.get("inconsistent_categories", {})

    if isinstance(inconsistent, dict) and inconsistent:

        add_paragraph(
            story,
            "Columns with inconsistent category values: "
            + ", ".join(map(str, inconsistent.keys())),
            styles
        )

    outliers = quality.get("potential_outliers", {})

    if isinstance(outliers, dict) and outliers:

        outlier_rows = []

        for column, result in outliers.items():

            if isinstance(result, dict):

                count = result.get(
                    "count",
                    result.get("outlier_count", "Detected")
                )

            else:
                count = result

            outlier_rows.append([
                column,
                format_value(count)
            ])

        add_table(
            story,
            ["Column", "Potential Outliers"],
            outlier_rows,
            styles
        )

    recommendations = quality.get("recommendations", [])

    if recommendations:

        add_paragraph(
            story,
            "Data quality actions:",
            styles
        )

        add_bullet_list(
            story,
            recommendations,
            styles
        )


# ======================================================
# DESCRIPTIVE STATISTICS
# ======================================================

def add_descriptive_statistics(story, eda, styles):

    if not isinstance(eda, dict):
        return

    statistics = eda.get("descriptive_statistics", {})

    if not isinstance(statistics, dict):
        return

    numerical_statistics = statistics.get(
        "numerical_statistics", {}
    )

    if not isinstance(numerical_statistics, dict):
        return

    rows = []

    for column, metrics in numerical_statistics.items():

        if not isinstance(metrics, dict):
            continue

        rows.append([
            column,
            format_value(metrics.get("mean")),
            format_value(metrics.get("median")),
            format_value(metrics.get("minimum")),
            format_value(metrics.get("maximum")),
            format_value(metrics.get("standard_deviation"))
        ])

    if rows:

        add_table(
            story,
            [
                "Column",
                "Mean",
                "Median",
                "Minimum",
                "Maximum",
                "Std. Dev."
            ],
            rows,
            styles
        )


# ======================================================
# CORRELATION ANALYSIS
# ======================================================

def add_correlation_analysis(story, eda, styles):

    if not isinstance(eda, dict):
        return

    correlation = eda.get(
        "correlation_analysis",
        eda.get("correlations", {})
    )

    if not isinstance(correlation, dict):
        return

    pairs = correlation.get("strong_correlations", [])

    if not pairs:

        add_paragraph(
            story,
            "No strong correlation pairs were identified.",
            styles
        )

        return

    rows = []

    for pair in pairs[:10]:

        if not isinstance(pair, dict):
            continue

        rows.append([
            f"{pair.get('column_1', 'N/A')} vs "
            f"{pair.get('column_2', 'N/A')}",
            format_value(pair.get("pearson_correlation")),
            format_value(pair.get("spearman_correlation")),
            str(pair.get("strength", "N/A")).title(),
            str(pair.get("direction", "N/A")).title()
        ])

    add_table(
        story,
        [
            "Column Pair",
            "Pearson",
            "Spearman",
            "Strength",
            "Direction"
        ],
        rows,
        styles
    )

    add_paragraph(
        story,
        "Note: Correlation indicates association, not causation.",
        styles
    )


# ======================================================
# TREND ANALYSIS
# ======================================================

def add_trend_analysis(story, eda, styles):

    if not isinstance(eda, dict):
        return

    trend_analysis = eda.get("trend_analysis", {})

    if not isinstance(trend_analysis, dict):
        return

    trends = trend_analysis.get(
        "trends",
        trend_analysis
    )

    if not isinstance(trends, dict) or not trends:

        add_paragraph(
            story,
            "No usable trend results were available.",
            styles
        )

        return

    aggregation_methods = trend_analysis.get(
        "aggregation_methods", {}
    )

    if not isinstance(aggregation_methods, dict):
        aggregation_methods = {}

    add_paragraph(
        story,
        "The following comparisons use the first and last "
        "available periods. They should not be interpreted "
        "as proof of continuous growth or decline.",
        styles
    )

    for column, result in trends.items():

        if not isinstance(result, dict):
            continue

        if result.get("status") != "success":
            continue

        period_values = result.get("period_values", {})

        if not isinstance(period_values, dict):
            continue

        valid_values = []

        for period, value in period_values.items():

            if isinstance(value, (int, float)):

                if math.isfinite(float(value)):
                    valid_values.append((period, value))

        if len(valid_values) < 2:
            continue

        first_period, first_value = valid_values[0]
        last_period, last_value = valid_values[-1]

        aggregation = result.get(
            "aggregation",
            aggregation_methods.get(column, "unknown")
        )

        change = result.get(
            "overall_change_percentage",
            result.get("overall_change_percent")
        )

        if isinstance(change, (int, float)):

            if change > 0:
                comparison = "increased"

            elif change < 0:
                comparison = "decreased"

            else:
                comparison = "remained unchanged"

            change_text = f"{abs(change):,.2f}%"

        else:

            comparison = "changed"
            change_text = "N/A"

        add_paragraph(
            story,
            str(column).replace("_", " ").title(),
            styles
        )

        rows = [
            ["Aggregation", str(aggregation).title()],
            ["First Period", format_period(first_period)],
            ["First Period Value", format_value(first_value)],
            ["Last Period", format_period(last_period)],
            ["Last Period Value", format_value(last_value)],
            ["Endpoint Change", change_text]
        ]

        add_table(
            story,
            ["Comparison Metric", "Value"],
            rows,
            styles
        )

        add_paragraph(
            story,
            (
                f"The monthly {aggregation} of {column} "
                f"{comparison} by {change_text} between "
                f"{format_period(first_period)} and "
                f"{format_period(last_period)}."
            ),
            styles
        )

        highest_period = result.get("highest_period")
        lowest_period = result.get("lowest_period")

        if highest_period or lowest_period:

            add_paragraph(
                story,
                (
                    f"Highest observed period: "
                    f"{format_period(highest_period)}. "
                    f"Lowest observed period: "
                    f"{format_period(lowest_period)}."
                ),
                styles
            )

    add_paragraph(
        story,
        "Aggregation explanation: Sum represents the total "
        "for a period, while mean represents the average "
        "value for that period. Monthly totals may change "
        "because the number of transactions also changes.",
        styles
    )


# ======================================================
# STATISTICAL ANALYSIS
# ======================================================

def add_statistical_analysis(story, statistical, styles):

    if not isinstance(statistical, dict):
        return

    if not statistical:

        add_paragraph(
            story,
            "No statistical test results were available for this analysis.",
            styles
        )

        return

    rows = []

    for test_name, result in statistical.items():

        if not isinstance(result, dict):
            continue

        rows.append([
            result.get("test_name", test_name),
            format_value(result.get("test_statistic")),
            format_value(result.get("p_value")),
            format_value(result.get("significance_level")),
            str(result.get("decision", "N/A"))
        ])

    if rows:

        add_table(
            story,
            [
                "Test",
                "Test Statistic",
                "P-Value",
                "Alpha",
                "Decision"
            ],
            rows,
            styles
        )

    for test_name, result in statistical.items():

        if not isinstance(result, dict):
            continue

        interpretation = result.get("interpretation")

        if interpretation:

            add_paragraph(
                story,
                f"{result.get('test_name', test_name)}: "
                f"{interpretation}",
                styles
            )


# ======================================================
# INSIGHTS AND RECOMMENDATIONS
# ======================================================

def add_insights(story, insights, styles):

    if not isinstance(insights, list) or not insights:

        add_paragraph(
            story,
            "No key insights were generated.",
            styles
        )

        return

    displayed_count = 0

    for insight in insights:

        if not isinstance(insight, dict):
            continue

        # Trends are already presented in the EDA section.
        # Skip them here to avoid duplicate report content.

        if insight.get("type") == "trend_endpoint_comparison":
            continue

        if displayed_count >= 15:
            break

        finding = insight.get("finding")

        if finding:

            add_paragraph(
                story,
                finding,
                styles
            )

        evidence = insight.get("evidence", {})

        if isinstance(evidence, dict):

            useful_evidence = []

            for key, value in evidence.items():

                if value is None:
                    continue

                display_key = key.replace(
                    "_", " "
                ).title()

                if key in [
                    "first_period",
                    "last_period",
                    "highest_period",
                    "lowest_period"
                ]:

                    display_value = format_period(value)

                else:

                    display_value = format_value(value)

                useful_evidence.append(
                    f"{display_key}: {display_value}"
                )

            if useful_evidence:

                add_paragraph(
                    story,
                    "Evidence: " + " | ".join(useful_evidence),
                    styles
                )

        caution = insight.get("caution")

        if caution:

            add_paragraph(
                story,
                "Caution: " + caution,
                styles
            )

        interpretation = insight.get("interpretation")

        if interpretation:

            add_paragraph(
                story,
                "Interpretation: " + interpretation,
                styles
            )

        displayed_count += 1

    if displayed_count == 0:

        add_paragraph(
            story,
            "No additional insights were available beyond the trend comparisons.",
            styles
        )


def add_recommendations(story, recommendations, styles):

    if not isinstance(recommendations, list) or not recommendations:

        add_paragraph(
            story,
            "No recommendations were generated.",
            styles
        )

        return

    for item in recommendations[:15]:

        if isinstance(item, dict):

            area = item.get("area", "General")

            recommendation = item.get(
                "recommendation",
                "No recommendation text available."
            )

            add_paragraph(
                story,
                f"{area}: {recommendation}",
                styles
            )

        else:

            add_paragraph(
                story,
                item,
                styles
            )


# ======================================================
# PDF FOOTER
# ======================================================

def add_page_footer(canvas, document):

    canvas.saveState()

    canvas.setFont("Helvetica", 8)

    canvas.setFillColor(
        colors.HexColor("#6B7280")
    )

    canvas.drawString(
        20 * mm,
        12 * mm,
        "Autonomous AI Data Analyst"
    )

    canvas.drawRightString(
        A4[0] - 20 * mm,
        12 * mm,
        f"Page {document.page}"
    )

    canvas.restoreState()


# ======================================================
# MAIN PDF GENERATOR
# ======================================================

def generate_pdf_report(
    report_data: dict,
    output_path: str = "reports/analysis_report.pdf"
) -> str:

    if not isinstance(report_data, dict):
        raise TypeError(
            "report_data must be a dictionary."
        )

    output_directory = os.path.dirname(output_path)

    if output_directory:
        os.makedirs(
            output_directory,
            exist_ok=True
        )

    styles = getSampleStyleSheet()

    styles.add(ParagraphStyle(
        name="ReportTitle",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=19,
        leading=24,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#172554"),
        spaceAfter=10
    ))

    styles.add(ParagraphStyle(
        name="SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12,
        leading=16,
        textColor=colors.HexColor("#1D4ED8"),
        spaceBefore=8,
        spaceAfter=5
    ))

    styles.add(ParagraphStyle(
        name="BodyTextCustom",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        alignment=TA_LEFT
    ))

    styles.add(ParagraphStyle(
        name="TableText",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=8,
        leading=10
    ))

    document = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        rightMargin=20 * mm,
        leftMargin=20 * mm,
        topMargin=18 * mm,
        bottomMargin=20 * mm,
        title=report_data.get(
            "title",
            "Data Analysis Report"
        ),
        author="Autonomous AI Data Analyst"
    )

    story = []

    # --------------------------------------------------
    # TITLE AND METADATA
    # --------------------------------------------------

    story.append(
        Paragraph(
            safe_text(
                report_data.get(
                    "title",
                    "Autonomous AI Data Analyst Report"
                )
            ),
            styles["ReportTitle"]
        )
    )

    story.append(
        Paragraph(
            f"Dataset: {safe_text(report_data.get('dataset_name', 'N/A'))}",
            styles["BodyTextCustom"]
        )
    )

    story.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%d %B %Y, %I:%M %p')}",
            styles["BodyTextCustom"]
        )
    )

    story.append(Spacer(1, 12))

    # --------------------------------------------------
    # EXECUTIVE SUMMARY
    # --------------------------------------------------

    add_heading(
        story,
        "Executive Summary",
        styles
    )

    add_paragraph(
        story,
        report_data.get("executive_summary", ""),
        styles
    )

    # --------------------------------------------------
    # DATASET OVERVIEW
    # --------------------------------------------------

    add_heading(
        story,
        "1. Dataset Overview",
        styles
    )

    add_dataset_overview(
        story,
        report_data.get("dataset_overview", {}),
        styles
    )

    # --------------------------------------------------
    # DATA QUALITY
    # --------------------------------------------------

    add_heading(
        story,
        "2. Data Quality Findings",
        styles
    )

    add_quality_findings(
        story,
        report_data.get("data_quality_findings", {}),
        styles
    )

    # --------------------------------------------------
    # EXPLORATORY DATA ANALYSIS
    # --------------------------------------------------

    eda = report_data.get("eda", {})

    add_heading(
        story,
        "3. Exploratory Data Analysis",
        styles
    )

    add_paragraph(
        story,
        "Descriptive statistics for the numerical columns:",
        styles
    )

    add_descriptive_statistics(
        story,
        eda,
        styles
    )

    add_paragraph(
        story,
        "Important relationships between numerical columns:",
        styles
    )

    add_correlation_analysis(
        story,
        eda,
        styles
    )

    add_paragraph(
        story,
        "Time-based analysis and period comparisons:",
        styles
    )

    add_trend_analysis(
        story,
        eda,
        styles
    )

    # --------------------------------------------------
    # STATISTICAL ANALYSIS
    # --------------------------------------------------

    add_heading(
        story,
        "4. Statistical Analysis",
        styles
    )

    add_statistical_analysis(
        story,
        report_data.get("statistical_analysis", {}),
        styles
    )

    # --------------------------------------------------
    # KEY INSIGHTS
    # --------------------------------------------------

    add_heading(
        story,
        "5. Key Insights",
        styles
    )

    add_insights(
        story,
        report_data.get("key_insights", []),
        styles
    )

    # --------------------------------------------------
    # RECOMMENDATIONS
    # --------------------------------------------------

    add_heading(
        story,
        "6. Recommendations",
        styles
    )

    add_recommendations(
        story,
        report_data.get("recommendations", []),
        styles
    )

    # --------------------------------------------------
    # LIMITATIONS
    # --------------------------------------------------

    add_heading(
        story,
        "7. Limitations and Assumptions",
        styles
    )

    add_bullet_list(
        story,
        report_data.get("limitations", []),
        styles
    )

    # --------------------------------------------------
    # CHART AVAILABILITY
    # --------------------------------------------------

    charts = report_data.get("charts", {})

    if isinstance(charts, dict) and charts:

        add_heading(
            story,
            "Charts Generated",
            styles
        )

        add_paragraph(
            story,
            "The analysis generated the following chart types: "
            + ", ".join(map(str, charts.keys()))
            + ". The interactive charts are available in the application.",
            styles
        )

    # --------------------------------------------------
    # BUILD PDF
    # --------------------------------------------------

    document.build(
        story,
        onFirstPage=add_page_footer,
        onLaterPages=add_page_footer
    )

    return output_path


# ======================================================
# TEST WITH ACTUAL AGENT RESULTS
# ======================================================

if __name__ == "__main__":

    import pandas as pd

    from agents.data_understanding_agent import (
        run_data_understanding_agent
    )

    from agents.eda_agent import run_eda_agent

    from agents.statistical_analysis_agent import (
        run_statistical_analysis_agent
    )

    from agents.insights_reporting_agent import (
        run_insights_reporting_agent
    )

    print("\nLoading evaluation dataset...")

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

    insights_results = run_insights_reporting_agent(
        data_understanding_results=data_results,
        eda_results=eda_results,
        statistical_results=statistical_results,
        dataset_name="ecommerce_sales.csv"
    )

    if insights_results.get("status") not in [
        "success",
        "partial_success"
    ]:

        raise RuntimeError(
            "Insights & Reporting Agent failed."
        )

    print("\nGenerating PDF from actual agent results...")

    pdf_path = generate_pdf_report(
        report_data=insights_results["report_data"],
        output_path="reports/ecommerce_analysis_report.pdf"
    )

    print("\nPDF REPORT GENERATED SUCCESSFULLY")
    print(f"Location: {pdf_path}")

    print("\nPDF SIZE")

    print(
        f"{os.path.getsize(pdf_path):,} bytes"
    )
























