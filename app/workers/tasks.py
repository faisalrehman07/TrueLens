"""RQ task functions (referenced by name from the queue)."""

from app.services.scans import process_scan_by_id


def process_scan_job(scan_id: str) -> None:
    process_scan_by_id(scan_id)
