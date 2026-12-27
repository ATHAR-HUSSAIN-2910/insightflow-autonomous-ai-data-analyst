
import csv
from io import BytesIO, StringIO

import pandas as pd
from fastapi import APIRouter, UploadFile, File, HTTPException

from backend.config import settings
from backend.services.dataset_store import store_dataset


router = APIRouter()

CHUNK_SIZE = 1024 * 1024


def decode_csv_content(file_content: bytes):
    """Decode CSV content using common spreadsheet encodings."""

    try:
        return file_content.decode("utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError:
        try:
            return file_content.decode("cp1252"), "cp1252"
        except UnicodeDecodeError:
            raise ValueError("Unsupported file encoding.")


def validate_column_names(header):
    """Validate and normalize CSV column names."""

    if not header:
        raise ValueError("The CSV file does not contain column headers.")

    cleaned_headers = []

    for column in header:
        cleaned_name = str(column).strip()

        if not cleaned_name:
            raise ValueError(
                "The CSV file contains an empty column name."
            )

        cleaned_headers.append(cleaned_name)

    normalized_headers = [
        column.casefold() for column in cleaned_headers
    ]

    if len(normalized_headers) != len(set(normalized_headers)):
        raise ValueError(
            "The CSV file contains duplicate column names."
        )

    return cleaned_headers


@router.post("/upload")
async def upload_csv_file(file: UploadFile = File(...)):

    file_name = file.filename or ""

    # --------------------------------------------------
    # 1. VALIDATE FILE EXTENSION
    # --------------------------------------------------

    if not file_name.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="The uploaded file is not CSV format."
        )

    # --------------------------------------------------
    # 2. READ FILE IN CHUNKS AND CHECK SIZE
    # --------------------------------------------------

    max_file_size = settings.max_file_size_mb * 1024 * 1024

    total_size = 0
    file_content = bytearray()

    try:
        while True:
            chunk = await file.read(CHUNK_SIZE)

            if not chunk:
                break

            total_size += len(chunk)

            if total_size > max_file_size:
                raise HTTPException(
                    status_code=413,
                    detail=(
                        f"File size exceeds "
                        f"{settings.max_file_size_mb} MB."
                    )
                )

            file_content.extend(chunk)

    finally:
        await file.close()

    if not file_content:
        raise HTTPException(
            status_code=400,
            detail="The uploaded CSV file is empty."
        )

    # --------------------------------------------------
    # 3. HANDLE FILE ENCODING
    # --------------------------------------------------

    try:
        csv_text, encoding = decode_csv_content(
            bytes(file_content)
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    # --------------------------------------------------
    # 4. VALIDATE CSV HEADER
    # --------------------------------------------------

    try:
        csv_reader = csv.reader(
            StringIO(csv_text),
            strict=True
        )

        header = next(csv_reader, None)

        column_names = validate_column_names(header)

    except (csv.Error, ValueError, StopIteration) as error:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid CSV header: {str(error)}"
        )

    # --------------------------------------------------
    # 5. READ CSV USING PANDAS
    # --------------------------------------------------

    try:
        df = pd.read_csv(
            BytesIO(bytes(file_content)),
            encoding=encoding,
            on_bad_lines="error"
        )

    except Exception:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unable to read the uploaded CSV file. "
                "Check its structure, delimiters and row formatting."
            )
        )

    # --------------------------------------------------
    # 6. NORMALIZE COLUMN NAMES
    # --------------------------------------------------

    df.columns = column_names

    # --------------------------------------------------
    # 7. VALIDATE DATASET DIMENSIONS
    # --------------------------------------------------

    rows, columns = df.shape

    if rows == 0:
        raise HTTPException(
            status_code=400,
            detail="The CSV file contains no data rows."
        )

    if columns == 0:
        raise HTTPException(
            status_code=400,
            detail="The CSV file contains no columns."
        )

    if df.empty or df.isna().all().all():
        raise HTTPException(
            status_code=400,
            detail="The CSV file does not contain usable data."
        )

    if rows > settings.max_rows:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Dataset exceeds the maximum row limit "
                f"of {settings.max_rows}."
            )
        )

    if columns > settings.max_columns:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Dataset exceeds the maximum column limit "
                f"of {settings.max_columns}."
            )
        )

    # --------------------------------------------------
    # 8. STORE VALIDATED DATASET
    # --------------------------------------------------

    dataset_id = store_dataset(df, file_name)

    # --------------------------------------------------
    # 9. RETURN UPLOAD INFORMATION
    # --------------------------------------------------

    return {
        "dataset_id": dataset_id,
        "file_name": file_name,
        "file_size_bytes": total_size,
        "encoding": encoding,
        "rows": rows,
        "columns": columns,
        "column_names": df.columns.tolist(),
        "status": "Dataset uploaded, validated and stored successfully."
    }
