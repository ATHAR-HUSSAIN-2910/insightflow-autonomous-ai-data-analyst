
from datetime import date, datetime
from pathlib import Path
from decimal import Decimal
from threading import Lock

import numpy as np
import pandas as pd

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.services.dataset_store import get_dataset
from backend.services.report_store import store_report

from agents.graph import run_analysis


router = APIRouter()


# --------------------------------------------------
# ANALYSIS CONCURRENCY CONTROL
# --------------------------------------------------

# Allow only one active analysis per backend process.
analysis_lock = Lock()


class AnalyzeRequest(BaseModel):
    dataset_id: str
    user_query: str = Field(
        ...,
        min_length=3,
        max_length=1000
    )


# --------------------------------------------------
# JSON SERIALIZATION
# --------------------------------------------------

def make_json_safe(value):
    """Convert agent results into JSON-serializable Python objects."""

    if value is None or value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, (str, int, float, bool)):
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    if isinstance(value, np.generic):
        return make_json_safe(value.item())

    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())

    if isinstance(value, pd.DataFrame):
        return make_json_safe(value.to_dict(orient="records"))

    if isinstance(value, (pd.Series, pd.Index)):
        return make_json_safe(value.tolist())

    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, Decimal):
        return float(value)

    if isinstance(value, dict):
        return {
            str(key): make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple, set)):
        return [make_json_safe(item) for item in value]

    # Handle Plotly figures.
    if callable(getattr(value, "to_plotly_json", None)):
        return make_json_safe(value.to_plotly_json())

    # Handle Pydantic models.
    if callable(getattr(value, "model_dump", None)):
        return make_json_safe(value.model_dump())

    # Handle older Pydantic models.
    if callable(getattr(value, "dict", None)):
        return make_json_safe(value.dict())

    return str(value)


# --------------------------------------------------
# ANALYSIS API
# --------------------------------------------------

@router.post("/analyze")
def analyze_dataset(request: AnalyzeRequest):

    # Retrieve uploaded dataset.

    dataset = get_dataset(request.dataset_id)

    if dataset is None:
        raise HTTPException(
            status_code=404,
            detail="Dataset not found. Please upload the CSV file again."
        )

    # --------------------------------------------------
    # CHECK CONCURRENT ANALYSIS
    # --------------------------------------------------

    if not analysis_lock.acquire(blocking=False):

        raise HTTPException(
            status_code=503,
            detail=(
                "Another analysis is currently running. "
                "Please wait and try again shortly."
            ),
            headers={
                "Retry-After": "5"
            }
        )

    try:

        df = dataset["dataframe"]
        file_name = dataset["file_name"]

        # --------------------------------------------------
        # EXECUTE MULTI-AGENT WORKFLOW
        # --------------------------------------------------

        result = run_analysis(
            df=df,
            user_query=request.user_query,
            dataset_name=file_name
        )

        if result.get("execution_status") == "failed":

            raise HTTPException(
                status_code=500,
                detail={
                    "message": "Analysis execution failed.",
                    "errors": result.get("errors", [])
                }
            )

        # --------------------------------------------------
        # EXTRACT AGENT RESULTS
        # --------------------------------------------------

        data_understanding = result.get(
            "data_understanding_results", {}
        )

        eda_results = result.get(
            "eda_results", {}
        )

        statistical_results = result.get(
            "statistical_results", {}
        )

        insights_results = result.get(
            "insights_results", {}
        )

        # --------------------------------------------------
        # RETRIEVE AND STORE REPORT
        # --------------------------------------------------

        report_data = result.get("report_data")

        if not isinstance(report_data, dict) or not report_data:

            report_data = insights_results.get(
                "report_data", {}
            )

        report_id = None

        if isinstance(report_data, dict) and report_data:

            report_id = store_report(report_data)

        # --------------------------------------------------
        # PREPARE API RESPONSE
        # --------------------------------------------------

        response = {
            "dataset_id": request.dataset_id,
            "dataset_name": file_name,
            "user_query": request.user_query,

            "execution": {
                "status": result.get("execution_status"),
                "analysis_plan": result.get("analysis_plan", ""),
                "requested_agents": result.get(
                    "requested_agents", []
                ),
                "completed_agents": result.get(
                    "completed_agents", []
                ),
                "errors": result.get("errors", [])
            },

            "summary": result.get("final_response", ""),

            "dataset_profile": data_understanding.get(
                "dataset_profile", {}
            ),

            "data_quality": data_understanding.get(
                "quality_report", {}
            ),

            "eda_results": {
                "descriptive_statistics": eda_results.get(
                    "descriptive_statistics", {}
                ),

                "correlations": eda_results.get(
                    "correlation_analysis",
                    eda_results.get("correlations", {})
                ),

                "categorical_analysis": eda_results.get(
                    "categorical_analysis", {}
                ),

                "outlier_analysis": eda_results.get(
                    "outlier_analysis", {}
                ),

                "trend_analysis": eda_results.get(
                    "trend_analysis", {}
                ),

                "charts": eda_results.get(
                    "charts", {}
                ),

                "errors": eda_results.get("errors", [])
            },

            "statistical_analysis": statistical_results,

            "key_insights": insights_results.get(
                "key_insights", []
            ),

            "recommendations": insights_results.get(
                "recommendations", []
            ),

            "limitations": insights_results.get(
                "limitations", []
            ),

            "report_id": report_id,

            "report_data": report_data
        }

        return make_json_safe(response)

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Analysis request failed: {str(error)}"
        )

    finally:

        # Always release the lock, including when an error occurs.
        analysis_lock.release()
