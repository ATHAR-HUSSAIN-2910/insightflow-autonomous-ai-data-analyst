
import json
import pandas as pd

from langchain_google_genai import ChatGoogleGenerativeAI

from backend.config import settings
from agents.state import AnalystState


# --------------------------------------------------
# INITIALISE GEMINI
# --------------------------------------------------

llm = ChatGoogleGenerativeAI(
    model=settings.gemini_model,
    google_api_key=settings.gemini_api_key,
    temperature=0,
    timeout=30,
    max_retries=2
)


ALLOWED_AGENTS = [
    "data_understanding",
    "eda",
    "statistical_analysis",
    "insights_reporting"
]


# --------------------------------------------------
# EXTRACT TEXT FROM GEMINI RESPONSE
# --------------------------------------------------

def extract_response_text(content) -> str:

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):

        text_parts = []

        for item in content:

            if isinstance(item, dict):

                if item.get("type") == "text":
                    text_parts.append(item.get("text", ""))

                elif "text" in item:
                    text_parts.append(str(item["text"]))

            elif isinstance(item, str):
                text_parts.append(item)

        return "\n".join(text_parts).strip()

    return str(content).strip()


# --------------------------------------------------
# PARSE GEMINI JSON RESPONSE
# --------------------------------------------------

def parse_supervisor_response(response_text: str) -> dict:

    if not response_text:
        raise ValueError("Gemini returned an empty response.")

    start_index = response_text.find("{")

    if start_index == -1:
        raise ValueError(
            "No JSON object found in Gemini response."
        )

    decoder = json.JSONDecoder(strict=False)

    try:
        result, _ = decoder.raw_decode(
            response_text[start_index:]
        )
    except json.JSONDecodeError as error:
        raise ValueError(
            f"Gemini returned invalid JSON: {error.msg}"
        ) from error

    if not isinstance(result, dict):
        raise ValueError(
            "Gemini response must be a JSON object."
        )

    return result


# --------------------------------------------------
# SUPERVISOR AGENT
# --------------------------------------------------

def run_supervisor_agent(state: AnalystState) -> dict:

    df = state.get("df")
    user_query = state.get("user_query", "")

    # --------------------------------------------------
    # INPUT VALIDATION
    # --------------------------------------------------

    if not isinstance(df, pd.DataFrame) or df.empty:

        return {
            "execution_status": "failed",
            "errors": [
                "A valid, non-empty dataset is required."
            ]
        }

    if not isinstance(user_query, str) or not user_query.strip():

        return {
            "execution_status": "failed",
            "errors": [
                "User query cannot be empty."
            ]
        }

    user_query = user_query.strip()

    # --------------------------------------------------
    # BUILD SUPERVISOR PROMPT
    # --------------------------------------------------

    prompt = f"""
You are the Supervisor of an Autonomous AI Data Analyst system.

Your task is to understand the user's question and select the
specialist agents required to answer it.

AVAILABLE AGENTS:

1. data_understanding
   - Dataset structure, data types, missing values,
     duplicates and data quality.

2. eda
   - Descriptive statistics, distributions, correlations,
     trends, categories and visualizations.

3. statistical_analysis
   - Hypothesis testing, statistical significance,
     correlation significance and statistical comparisons.

4. insights_reporting
   - Combines available agent results into useful insights,
     recommendations and a final report.

ROUTING RULES:

- Always include data_understanding.
- Always include insights_reporting.
- Include eda when the question requires exploration,
  descriptive analysis, trends, categories or charts.
- Include statistical_analysis when the question requires
  hypothesis testing, significance testing or statistical
  comparisons.
- Include both eda and statistical_analysis when necessary.
- Do not select unnecessary agents.
- Do not include eda for basic dataset profiling,
  including dataset shape, column names, data types,
  and identification of numerical and categorical columns,
  unless the user explicitly requests exploratory analysis.
  
DATASET INFORMATION:

Rows: {len(df)}
Columns: {len(df.columns)}
Column names: {list(df.columns)}

USER QUESTION:

{user_query}

Return ONLY valid JSON in this structure:

{{
    "analysis_plan": "Brief explanation of the analysis plan",
    "requested_agents": [
        "data_understanding",
        "eda",
        "insights_reporting"
    ]
}}

Use only the four allowed agent names.
Do not include Markdown or additional text.
"""

    # --------------------------------------------------
    # CALL GEMINI AND VALIDATE RESPONSE
    # --------------------------------------------------

    try:

        response = llm.invoke(prompt)

        response_text = extract_response_text(
            response.content
        )

        result = parse_supervisor_response(
            response_text
        )

        # Validate analysis plan.

        analysis_plan = result.get("analysis_plan")

        if (
            not isinstance(analysis_plan, str)
            or not analysis_plan.strip()
        ):
            raise ValueError(
                "Invalid analysis plan returned by Gemini."
            )

        # Validate requested agents.

        requested_agents = result.get("requested_agents")

        if not isinstance(requested_agents, list):
            raise ValueError(
                "Invalid agent selection returned by Gemini."
            )

        # Keep valid agents and remove duplicates.

        requested_agents = [
            agent
            for agent in dict.fromkeys(requested_agents)
            if isinstance(agent, str)
            and agent in ALLOWED_AGENTS
        ]

        # Always include Data Understanding.

        if "data_understanding" not in requested_agents:

            requested_agents.insert(
                0,
                "data_understanding"
            )

        # Always include Insights & Reporting.

        if "insights_reporting" not in requested_agents:

            requested_agents.append(
                "insights_reporting"
            )

        return {
            "analysis_plan": analysis_plan.strip(),
            "requested_agents": requested_agents,
            "execution_status": "planned",
            "errors": []
        }

    # --------------------------------------------------
    # ERROR HANDLING
    # --------------------------------------------------

    except ValueError as error:

        return {
            "execution_status": "failed",
            "errors": [
                f"Supervisor response validation failed: {str(error)}"
            ]
        }

    except Exception as error:

        error_message = str(error)

        return {
            "execution_status": "failed",
            "errors": [
                "Gemini supervisor request failed. "
                "The request may have timed out, encountered "
                "an API error, or exhausted its retry attempts. "
                f"Details: {error_message}"
            ]
        }
