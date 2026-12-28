"""python -m secondbrain.queues.worker   (start several for parallel ingestion)"""
import os

from dotenv import load_dotenv
load_dotenv()

from rq import SimpleWorker
from rq.timeouts import TimerDeathPenalty

from secondbrain.queues.client import queue, redis_connection


class WindowsWorker(SimpleWorker):
    death_penalty_class = TimerDeathPenalty  # the default uses SIGALRM, which Windows does not have


if __name__ == "__main__":
    worker_class = WindowsWorker if os.name == "nt" else SimpleWorker
    # Short lifetime: a crashed worker stops counting as available after about two minutes instead of eight.
    worker_class([queue], connection=redis_connection, worker_ttl=60).work(with_scheduler=True)
