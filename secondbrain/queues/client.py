import os

from redis import Redis
from rq import Queue, Retry, Worker

from secondbrain.core.logger import get_logger

logger = get_logger("queues.client")

redis_url = os.getenv("REDIS_URL", "redis://localhost:6379")
redis_connection = Redis.from_url(redis_url, socket_connect_timeout=1)
queue = Queue(os.getenv("RQ_QUEUE", "default"), connection=redis_connection)

# A job whose worker died is put back in the queue and run again (every job here is safe to repeat).
RETRY = Retry(max=2, interval=[10, 60])


def worker_available() -> bool:
    """Is a worker listening on our queue?"""
    try:
        return any(queue.name in w.queue_names() for w in Worker.all(connection=redis_connection))
    except Exception as e:
        logger.info(f"Queue not available: {type(e).__name__}")
        return False
