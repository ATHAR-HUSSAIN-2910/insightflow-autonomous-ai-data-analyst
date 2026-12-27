
import os
import tempfile

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from starlette.background import BackgroundTask

from backend.services.report_store import get_report
from tools.report_generation import generate_pdf_report

router = APIRouter(prefix="/reports", tags=["Reports"])


@router.get("/{report_id}/download")
def download_report(report_id: str):

    # Retrieve the previously generated report.
    report_data = get_report(report_id)

    if not report_data:
        raise HTTPException(
            status_code=404,
            detail="Report not found. It may have expired or been cleared."
        )

    temp_file = None

    try:
        # Create a temporary PDF file.
        temp_file = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        )
        pdf_path = temp_file.name
        temp_file.close()

        # Generate PDF using the stored report data.
        generate_pdf_report(
            report_data=report_data,
            output_path=pdf_path
        )

        # Create a safe download filename.
        dataset_name = os.path.basename(
            report_data.get("dataset_name", "analysis")
        )
        dataset_name = os.path.splitext(dataset_name)[0]
        filename = f"{dataset_name}_analysis_report.pdf"

        # Delete the temporary file after the response is sent.
        return FileResponse(
            path=pdf_path,
            media_type="application/pdf",
            filename=filename,
            background=BackgroundTask(os.remove, pdf_path)
        )

    except Exception as error:

        if temp_file is not None:
            try:
                os.remove(temp_file.name)
            except OSError:
                pass

        raise HTTPException(
            status_code=500,
            detail=f"Unable to generate PDF report: {str(error)}"
        )
