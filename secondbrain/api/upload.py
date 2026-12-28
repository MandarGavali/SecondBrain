from fastapi import APIRouter, Response, UploadFile

from secondbrain.core.logger import get_logger
from secondbrain.documents import registry
from secondbrain.queues.jobs import submit_file

logger = get_logger("api.upload")
router = APIRouter()


@router.post("/upload")
def upload_file(file: UploadFile, response: Response):
    """Upload a PDF, DOCX or TXT file (20 MB / 300 pages).

    With a queue worker running it returns 202 at once and `GET /documents/{doc_id}` shows the progress.
    Without one the file is indexed before the response. An invalid file gives 400 with the reason.
    """
    result = submit_file(file.file, file.filename or "")
    logger.info(f"Upload {result['doc_id']}: {result['status']}")
    if result["status"] == registry.UPLOADED:
        response.status_code = 202
    elif result["status"] == registry.REJECTED:
        response.status_code = 400
        return {"detail": result["error"], **result}
    return result
