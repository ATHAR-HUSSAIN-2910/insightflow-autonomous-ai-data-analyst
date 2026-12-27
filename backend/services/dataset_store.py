
from collections import OrderedDict
from threading import Lock
from time import monotonic
from uuid import uuid4

import pandas as pd


# --------------------------------------------------
# STORAGE CONFIGURATION
# --------------------------------------------------

MAX_STORED_DATASETS = 5

# Expire datasets after 30 minutes of inactivity.
DATASET_TTL_SECONDS = 30 * 60

_datasets = OrderedDict()

# Protect shared in-memory storage.
_dataset_lock = Lock()


# --------------------------------------------------
# CLEANUP
# --------------------------------------------------

def _remove_expired_datasets():
    """Remove datasets that have exceeded their inactivity limit."""

    current_time = monotonic()

    expired_ids = [
        dataset_id
        for dataset_id, dataset in _datasets.items()
        if current_time - dataset["last_accessed"]
        >= DATASET_TTL_SECONDS
    ]

    for dataset_id in expired_ids:
        del _datasets[dataset_id]


# --------------------------------------------------
# STORE DATASET
# --------------------------------------------------

def store_dataset(df: pd.DataFrame, file_name: str) -> str:
    """Store a DataFrame and return its unique dataset ID."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Cannot store an empty DataFrame.")

    dataset_id = str(uuid4())

    with _dataset_lock:

        # Remove expired datasets first.
        _remove_expired_datasets()

        _datasets[dataset_id] = {
            "dataframe": df,
            "file_name": file_name,
            "last_accessed": monotonic()
        }

        # Enforce the maximum storage limit.
        while len(_datasets) > MAX_STORED_DATASETS:
            _datasets.popitem(last=False)

    return dataset_id


# --------------------------------------------------
# RETRIEVE DATASET
# --------------------------------------------------

def get_dataset(dataset_id: str):
    """Retrieve a dataset and refresh its inactivity timer."""

    with _dataset_lock:

        # Remove expired datasets before retrieval.
        _remove_expired_datasets()

        dataset = _datasets.get(dataset_id)

        if dataset is None:
            return None

        # Refresh the inactivity timer.
        dataset["last_accessed"] = monotonic()

        # Move recently accessed dataset to the end.
        _datasets.move_to_end(dataset_id)

        return dataset


# --------------------------------------------------
# DELETE DATASET
# --------------------------------------------------

def delete_dataset(dataset_id: str) -> bool:
    """Delete a stored dataset."""

    with _dataset_lock:

        if dataset_id in _datasets:
            del _datasets[dataset_id]
            return True

        return False
