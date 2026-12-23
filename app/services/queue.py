"""Queue abstraction.

- InlineQueue: runs analysis immediately in the API process (dev/tests).
- RQQueue: enqueues to Redis; app/workers/worker.py processes jobs
  (production). If Redis is unreachable, we log and fall back to inline
  so a scan never silently disappears.
"""

import logging
from typing import Protocol

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class ScanQueue(Protocol):
    def enqueue(self, scan_id: str) -> None: ...


class InlineQueue:
    def enqueue(self, scan_id: str) -> None:
        from app.services.scans import process_scan_by_id

        process_scan_by_id(scan_id)


class RQQueue:
    def __init__(self, redis_url: str, queue_name: str):
        self.redis_url = redis_url
        self.queue_name = queue_name

    def enqueue(self, scan_id: str) -> None:
        try:
            from redis import Redis
            from rq import Queue

            queue = Queue(self.queue_name, connection=Redis.from_url(self.redis_url))
            queue.enqueue("app.workers.tasks.process_scan_job", scan_id)
        except Exception:
            logger.exception(
                "Could not enqueue scan %s to Redis; running inline instead",
                scan_id,
            )
            InlineQueue().enqueue(scan_id)


def get_queue() -> ScanQueue:
    settings = get_settings()
    if settings.queue_mode.lower() == "rq":
        return RQQueue(settings.redis_url, settings.queue_name)
    return InlineQueue()
