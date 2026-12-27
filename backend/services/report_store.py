
from collections import OrderedDict
from threading import Lock
from time import monotonic
from uuid import uuid4


MAX_STORED_REPORTS = 10
REPORT_TTL_SECONDS = 30 * 60  # 30 minutes of inactivity

_reports = OrderedDict()
_report_lock = Lock()


def _remove_expired_reports():
    """Remove reports that have been inactive for 30 minutes."""

    current_time = monotonic()

    expired_report_ids = [
        report_id
        for report_id, report_info in _reports.items()
        if current_time - report_info["last_accessed"] >= REPORT_TTL_SECONDS
    ]

    for report_id in expired_report_ids:
        del _reports[report_id]


def store_report(report_data: dict) -> str:
    """
    Store generated report data temporarily in memory.
    Returns a unique report ID.
    """

    if not isinstance(report_data, dict) or not report_data:
        raise ValueError("A valid report_data dictionary is required.")

    with _report_lock:
        _remove_expired_reports()

        report_id = str(uuid4())

        _reports[report_id] = {
            "report_data": report_data,
            "last_accessed": monotonic()
        }

        # Keep memory usage bounded.
        while len(_reports) > MAX_STORED_REPORTS:
            _reports.popitem(last=False)

        return report_id


def get_report(report_id: str):
    """Retrieve report data and refresh its inactivity timer."""

    with _report_lock:
        _remove_expired_reports()

        report_info = _reports.get(report_id)

        if report_info is None:
            return None

        report_info["last_accessed"] = monotonic()
        _reports.move_to_end(report_id)

        return report_info["report_data"]


def delete_report(report_id: str) -> bool:
    """Delete a stored report."""

    with _report_lock:
        _remove_expired_reports()

        if report_id in _reports:
            del _reports[report_id]
            return True

        return False
