
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.config import settings
from backend.services.report_store import store_report
from backend.api import analyze as analyze_api
from backend.api import report as report_api


client = TestClient(app)


@pytest.fixture
def sample_csv():
    return b"city,sales,quantity\nHyderabad,5000,5\nMumbai,7000,7\n"


@pytest.fixture
def uploaded_dataset(sample_csv):
    response = client.post(
        "/upload",
        files={
            "file": (
                "test_sales.csv",
                sample_csv,
                "text/csv"
            )
        }
    )

    assert response.status_code == 200

    return response.json()


# --------------------------------------------------
# 1. HEALTH ENDPOINT
# --------------------------------------------------

def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["application"] == "Autonomous AI Data Analyst"
    assert data["model"] == settings.gemini_model


# --------------------------------------------------
# 2. CSV UPLOAD TESTS
# --------------------------------------------------

def test_upload_valid_csv(sample_csv):
    response = client.post(
        "/upload",
        files={
            "file": ("sales.csv", sample_csv, "text/csv")
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["file_name"] == "sales.csv"
    assert data["rows"] == 2
    assert data["columns"] == 3
    assert data["column_names"] == [
        "city",
        "sales",
        "quantity"
    ]
    assert data["dataset_id"]
    assert data["encoding"] == "utf-8-sig"
    assert data["status"] == (
        "Dataset uploaded, validated and stored successfully."
    )


def test_upload_rejects_non_csv_file():
    response = client.post(
        "/upload",
        files={
            "file": (
                "document.txt",
                b"This is not a CSV file.",
                "text/plain"
            )
        }
    )

    assert response.status_code == 400
    assert "not CSV" in response.json()["detail"]


def test_upload_rejects_empty_file():
    response = client.post(
        "/upload",
        files={
            "file": ("empty.csv", b"", "text/csv")
        }
    )

    assert response.status_code == 400
    assert "empty" in response.json()["detail"].lower()


def test_upload_rejects_csv_without_data_rows():
    response = client.post(
        "/upload",
        files={
            "file": (
                "headers_only.csv",
                b"city,sales,quantity\n",
                "text/csv"
            )
        }
    )

    assert response.status_code == 400
    assert "no data rows" in response.json()["detail"]


def test_upload_rejects_invalid_csv():
    response = client.post(
        "/upload",
        files={
            "file": ("invalid.csv", b"", "text/csv")
        }
    )

    assert response.status_code == 400


def test_upload_rejects_row_limit(sample_csv, monkeypatch):
    monkeypatch.setattr(settings, "max_rows", 1)

    response = client.post(
        "/upload",
        files={
            "file": (
                "too_many_rows.csv",
                sample_csv,
                "text/csv"
            )
        }
    )

    assert response.status_code == 400
    assert "row limit" in response.json()["detail"].lower()


def test_upload_rejects_column_limit(sample_csv, monkeypatch):
    monkeypatch.setattr(settings, "max_columns", 2)

    response = client.post(
        "/upload",
        files={
            "file": (
                "too_many_columns.csv",
                sample_csv,
                "text/csv"
            )
        }
    )

    assert response.status_code == 400
    assert "column limit" in response.json()["detail"].lower()


def test_upload_rejects_file_size_limit(monkeypatch):
    monkeypatch.setattr(settings, "max_file_size_mb", 1)

    large_content = (
        b"city,sales\n"
        + b"Hyderabad,5000\n" * 80000
    )

    response = client.post(
        "/upload",
        files={
            "file": (
                "large.csv",
                large_content,
                "text/csv"
            )
        }
    )

    assert response.status_code == 413
    assert "exceeds" in response.json()["detail"].lower()


# --------------------------------------------------
# 3. CSV EDGE-CASE TESTS
# --------------------------------------------------

def test_upload_handles_utf8_bom():
    content = (
        "\ufeffcity,sales\nHyderabad,5000\n"
    ).encode("utf-8")

    response = client.post(
        "/upload",
        files={
            "file": ("bom.csv", content, "text/csv")
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["encoding"] == "utf-8-sig"
    assert data["column_names"] == ["city", "sales"]


def test_upload_handles_windows_1252_encoding():
    content = (
        "city,product\nHyderabad,café\n"
    ).encode("cp1252")

    response = client.post(
        "/upload",
        files={
            "file": ("windows.csv", content, "text/csv")
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["encoding"] == "cp1252"
    assert data["rows"] == 1


def test_upload_rejects_duplicate_column_names():
    content = b"city,City,sales\nHyderabad,Delhi,5000\n"

    response = client.post(
        "/upload",
        files={
            "file": ("duplicate.csv", content, "text/csv")
        }
    )

    assert response.status_code == 400
    assert "duplicate column" in response.json()["detail"].lower()


def test_upload_rejects_empty_column_name():
    content = b"city,,sales\nHyderabad,Delhi,5000\n"

    response = client.post(
        "/upload",
        files={
            "file": ("empty_header.csv", content, "text/csv")
        }
    )

    assert response.status_code == 400
    assert "empty column name" in response.json()["detail"].lower()


def test_upload_normalizes_column_whitespace():
    content = (
        b" city , sales , quantity \n"
        b"Hyderabad,5000,5\n"
    )

    response = client.post(
        "/upload",
        files={
            "file": ("whitespace.csv", content, "text/csv")
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["column_names"] == [
        "city",
        "sales",
        "quantity"
    ]


def test_upload_rejects_csv_with_only_blank_values():
    content = b"city,sales\n,\n,\n"

    response = client.post(
        "/upload",
        files={
            "file": ("blank.csv", content, "text/csv")
        }
    )

    assert response.status_code == 400
    assert "usable data" in response.json()["detail"].lower()


# --------------------------------------------------
# 4. ANALYSIS ENDPOINT TESTS
# --------------------------------------------------

def test_analyze_rejects_unknown_dataset():
    response = client.post(
        "/analyze",
        json={
            "dataset_id": "invalid-dataset-id",
            "user_query": "Analyse the sales data."
        }
    )

    assert response.status_code == 404
    assert "Dataset not found" in response.json()["detail"]


def test_analyze_rejects_short_query(uploaded_dataset):
    response = client.post(
        "/analyze",
        json={
            "dataset_id": uploaded_dataset["dataset_id"],
            "user_query": "Hi"
        }
    )

    assert response.status_code == 422


def test_analyze_success(uploaded_dataset, monkeypatch):
    fake_report_data = {
        "title": "Sales Analysis Report",
        "dataset_name": "test_sales.csv",
        "executive_summary": "Sales analysis completed.",
        "dataset_overview": {},
        "data_quality_findings": [],
        "eda": {},
        "statistical_analysis": {},
        "key_insights": [],
        "recommendations": [],
        "limitations": [],
        "charts": []
    }

    fake_result = {
        "execution_status": "completed",
        "analysis_plan": "Understand and analyse the dataset.",
        "requested_agents": [
            "data_understanding",
            "eda",
            "insights_reporting"
        ],
        "completed_agents": [
            "data_understanding",
            "eda",
            "insights_reporting"
        ],
        "errors": [],
        "final_response": "Sales analysis completed successfully.",
        "data_understanding_results": {
            "dataset_profile": {
                "rows": 2,
                "columns": 3
            },
            "quality_report": {
                "total_detected_issues": 0
            }
        },
        "eda_results": {
            "descriptive_statistics": {},
            "correlation_analysis": {},
            "categorical_analysis": {},
            "outlier_analysis": {},
            "trend_analysis": {},
            "charts": {},
            "errors": []
        },
        "statistical_results": {},
        "insights_results": {
            "key_insights": [],
            "recommendations": [],
            "limitations": [],
            "report_data": fake_report_data
        },
        "report_data": fake_report_data
    }

    monkeypatch.setattr(
        analyze_api,
        "run_analysis",
        lambda **kwargs: fake_result
    )

    response = client.post(
        "/analyze",
        json={
            "dataset_id": uploaded_dataset["dataset_id"],
            "user_query": "Analyse the sales data."
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["execution"]["status"] == "completed"
    assert data["summary"] == "Sales analysis completed successfully."
    assert data["dataset_name"] == "test_sales.csv"
    assert data["report_id"]
    assert data["report_data"]["title"] == "Sales Analysis Report"


# --------------------------------------------------
# 5. PDF REPORT DOWNLOAD TESTS
# --------------------------------------------------

def test_download_pdf_report(monkeypatch):
    report_data = {
        "title": "Test Report",
        "dataset_name": "test_sales.csv",
        "executive_summary": "Test report generated.",
        "dataset_overview": {},
        "data_quality_findings": [],
        "eda": {},
        "statistical_analysis": {},
        "key_insights": [],
        "recommendations": [],
        "limitations": [],
        "charts": []
    }

    report_id = store_report(report_data)

    def fake_pdf_generator(report_data, output_path):
        Path(output_path).write_bytes(
            b"%PDF-1.4\nMock PDF content\n"
        )
        return output_path

    monkeypatch.setattr(
        report_api,
        "generate_pdf_report",
        fake_pdf_generator
    )

    response = client.get(
        f"/reports/{report_id}/download"
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert "test_sales_analysis_report.pdf" in (
        response.headers["content-disposition"]
    )
    assert response.content.startswith(b"%PDF-1.4")


def test_download_rejects_unknown_report():
    response = client.get(
        "/reports/invalid-report-id/download"
    )

    assert response.status_code == 404
    assert "Report not found" in response.json()["detail"]
