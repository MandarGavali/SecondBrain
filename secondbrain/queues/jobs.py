"""Background work: document ingestion and memory reflection."""
import shutil
from pathlib import Path

from secondbrain.config import settings
from secondbrain.core.exceptions import DocumentRejected
from secondbrain.core.logger import get_logger
from secondbrain.documents import registry

logger = get_logger("queues.jobs")

# Uploads wait here until they are indexed, then they are deleted. API and worker share this folder.
TMP_DIR = Path(__file__).resolve().parents[1] / "data" / "tmp"


def submit_file(stream, filename: str) -> dict:
    """Validate an uploaded file, register it and index it (in the queue if a worker is running)."""
    from secondbrain.rag.loaders.document_loader import safe_name, validate_file

    name = safe_name(filename)
    doc_id = registry.new_doc_id()
    folder = TMP_DIR / doc_id
    folder.mkdir(parents=True)
    path = folder / f"upload{Path(name).suffix.lower()}"
    submitted = False
    try:
        limit, size = settings.upload_max_mb * 1024 * 1024, 0
        with open(path, "wb") as out:
            while block := stream.read(1024 * 1024):
                size += len(block)
                if size > limit:
                    raise DocumentRejected(f"The file is larger than {settings.upload_max_mb} MB.")
                out.write(block)
        info = validate_file(path, name)
        registry.create(doc_id, name, info["type"], info["size"], info["pages"])
        submitted = True
    finally:
        if not submitted:
            shutil.rmtree(folder, ignore_errors=True)

    mode = settings.upload_mode.lower()
    if mode != "inline":
        from secondbrain.queues.client import RETRY, queue, worker_available

        if mode == "queue" or worker_available():
            job = queue.enqueue(process_document, doc_id, str(path), name, retry=RETRY, job_timeout=900,
                                description=f"index {doc_id}")
            return {"doc_id": doc_id, "document": name, "status": registry.UPLOADED, "job_id": job.id}
    return {"document": name, **process_document(doc_id, str(path), name)}


def process_document(doc_id: str, path: str, name: str) -> dict:
    """Job: index one document. A rejected document is a normal result; other errors are retried by the queue."""
    from secondbrain.rag.pipeline import ingest_document

    done = True
    try:
        return ingest_document(path, doc_id, name)
    except DocumentRejected as e:
        registry.set_status(doc_id, registry.REJECTED, error=str(e))
        return {"doc_id": doc_id, "status": registry.REJECTED, "error": str(e), "chunks_indexed": 0}
    except Exception as e:
        logger.exception(f"{doc_id}: ingestion failed")
        done = not _retries_left()
        message = "Indexing failed: " + ("the Gemini API quota is used up." if "RESOURCE_EXHAUSTED" in str(e)
                                         else "a service is not available.") + " Please upload the file again later."
        registry.set_status(doc_id, registry.REJECTED if done else registry.UPLOADED, error=message)
        raise
    finally:
        if done:
            shutil.rmtree(Path(path).parent, ignore_errors=True)


def _retries_left() -> bool:
    from rq import get_current_job

    job = get_current_job()
    return bool(job and job.retries_left)


def reflect_session_job(user_id: str, transcript: list):
    """Job: AAM reflection after a conversation ends."""
    from secondbrain.memory.reflection import reflect_session

    return reflect_session(user_id, transcript)
