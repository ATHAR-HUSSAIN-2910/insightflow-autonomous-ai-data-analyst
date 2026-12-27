
import pandas as pd
import pytest

from backend.services import dataset_store, report_store


# --------------------------------------------------
# TEST FIXTURE
# --------------------------------------------------

@pytest.fixture(autouse=True)
def clear_stores():
    """Start every test with empty storage."""

    with dataset_store._dataset_lock:
        dataset_store._datasets.clear()

    with report_store._report_lock:
        report_store._reports.clear()

    yield

    with dataset_store._dataset_lock:
        dataset_store._datasets.clear()

    with report_store._report_lock:
        report_store._reports.clear()


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "name": ["Alice", "Bob", "Charlie"],
        "sales": [100, 200, 300]
    })


# --------------------------------------------------
# DATASET STORAGE TESTS
# --------------------------------------------------

def test_store_and_retrieve_dataset(sample_df):
    dataset_id = dataset_store.store_dataset(
        sample_df,
        "sample.csv"
    )

    result = dataset_store.get_dataset(dataset_id)

    assert result is not None
    assert result["file_name"] == "sample.csv"
    assert result["dataframe"].equals(sample_df)


def test_delete_dataset(sample_df):
    dataset_id = dataset_store.store_dataset(
        sample_df,
        "sample.csv"
    )

    assert dataset_store.delete_dataset(dataset_id) is True
    assert dataset_store.get_dataset(dataset_id) is None


def test_dataset_capacity_limit(sample_df):
    dataset_ids = []

    for index in range(dataset_store.MAX_STORED_DATASETS + 1):
        dataset_id = dataset_store.store_dataset(
            sample_df,
            f"dataset_{index}.csv"
        )
        dataset_ids.append(dataset_id)

    assert len(dataset_store._datasets) == 5

    # The oldest dataset should have been removed.
    assert dataset_store.get_dataset(dataset_ids[0]) is None

    # The newest dataset should still exist.
    assert dataset_store.get_dataset(dataset_ids[-1]) is not None


def test_dataset_expiration(sample_df, monkeypatch):
    clock = {"now": 1000.0}

    monkeypatch.setattr(
        dataset_store,
        "monotonic",
        lambda: clock["now"]
    )

    dataset_id = dataset_store.store_dataset(
        sample_df,
        "sample.csv"
    )

    # Simulate 30 minutes passing.
    clock["now"] += dataset_store.DATASET_TTL_SECONDS

    assert dataset_store.get_dataset(dataset_id) is None


def test_dataset_access_refreshes_expiration(sample_df, monkeypatch):
    clock = {"now": 1000.0}

    monkeypatch.setattr(
        dataset_store,
        "monotonic",
        lambda: clock["now"]
    )

    dataset_id = dataset_store.store_dataset(
        sample_df,
        "sample.csv"
    )

    # Advance 29 minutes.
    clock["now"] += 29 * 60

    # Access should refresh the timer.
    assert dataset_store.get_dataset(dataset_id) is not None

    # Another 29 minutes should not expire it.
    clock["now"] += 29 * 60

    assert dataset_store.get_dataset(dataset_id) is not None

    # Now advance another 30 minutes.
    clock["now"] += 30 * 60

    assert dataset_store.get_dataset(dataset_id) is None


# --------------------------------------------------
# REPORT STORAGE TESTS
# --------------------------------------------------

def test_store_and_retrieve_report():
    report_data = {
        "title": "Sales Analysis",
        "executive_summary": "Sales increased."
    }

    report_id = report_store.store_report(report_data)

    result = report_store.get_report(report_id)

    assert result == report_data


def test_delete_report():
    report_data = {
        "title": "Sales Analysis"
    }

    report_id = report_store.store_report(report_data)

    assert report_store.delete_report(report_id) is True
    assert report_store.get_report(report_id) is None


def test_report_capacity_limit():
    report_ids = []

    for index in range(report_store.MAX_STORED_REPORTS + 1):
        report_id = report_store.store_report({
            "title": f"Report {index}"
        })
        report_ids.append(report_id)

    assert len(report_store._reports) == 10

    # The oldest report should have been removed.
    assert report_store.get_report(report_ids[0]) is None

    # The newest report should still exist.
    assert report_store.get_report(report_ids[-1]) is not None


def test_report_expiration(monkeypatch):
    clock = {"now": 1000.0}

    monkeypatch.setattr(
        report_store,
        "monotonic",
        lambda: clock["now"]
    )

    report_id = report_store.store_report({
        "title": "Sales Analysis"
    })

    # Simulate 30 minutes passing.
    clock["now"] += report_store.REPORT_TTL_SECONDS

    assert report_store.get_report(report_id) is None


def test_report_access_refreshes_expiration(monkeypatch):
    clock = {"now": 1000.0}

    monkeypatch.setattr(
        report_store,
        "monotonic",
        lambda: clock["now"]
    )

    report_id = report_store.store_report({
        "title": "Sales Analysis"
    })

    # Advance 29 minutes.
    clock["now"] += 29 * 60

    assert report_store.get_report(report_id) is not None

    # Another 29 minutes should not expire it.
    clock["now"] += 29 * 60

    assert report_store.get_report(report_id) is not None

    # Advance another 30 minutes.
    clock["now"] += 30 * 60

    assert report_store.get_report(report_id) is None
