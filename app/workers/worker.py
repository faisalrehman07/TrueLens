"""RQ worker entry point:  python -m app.workers.worker"""

import logging

from redis import Redis
from rq import Queue, Worker

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import init_db

logger = logging.getLogger(__name__)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    init_db()
    connection = Redis.from_url(settings.redis_url)
    queue = Queue(settings.queue_name, connection=connection)
    logger.info("TrueLens worker listening on queue '%s'", settings.queue_name)
    Worker([queue], connection=connection).work()


if __name__ == "__main__":
    main()
