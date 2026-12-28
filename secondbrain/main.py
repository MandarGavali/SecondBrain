from dotenv import load_dotenv
load_dotenv()

import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from secondbrain.core.exceptions import GeminiError, SecondBrainError, ValidationError
from secondbrain.core.logger import get_logger

logger = get_logger("main")

from secondbrain.api.chat import router as chat_router
from secondbrain.api.upload import router as upload_router
from secondbrain.api.jobs import router as jobs_router
from secondbrain.api.documents import router as documents_router
from secondbrain.api.insights import router as insights_router
from secondbrain.api.review import router as review_router

def _warm_up():
    """Open the memory, vector and session stores before the first question, which would otherwise wait seconds."""
    try:
        from secondbrain.agent.service import get_adaptive_graph
        from secondbrain.lomcp.predictor import get_index
        from secondbrain.memory.memory_manager import get_memory_manager

        get_adaptive_graph()
        get_memory_manager()
        get_index().entries
        logger.info("Stores are ready")
    except Exception as e:  # the API still starts; each request reports its own problem
        logger.warning(f"Warm-up incomplete: {type(e).__name__}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_warm_up, daemon=True).start()
    yield


app = FastAPI(
    lifespan=lifespan,
    title="Agentic Knowledge Navigator",
    description="Intelligent document management with hybrid memory (codebase name: SecondBrain).",
)

app.include_router(chat_router)
app.include_router(upload_router)
app.include_router(jobs_router)
app.include_router(documents_router)
app.include_router(insights_router)
app.include_router(review_router)

@app.exception_handler(ValidationError)
async def validation_exception_handler(request: Request, exc: ValidationError):
    """Bad file or question: tell the user what to change."""
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(GeminiError)
async def gemini_exception_handler(request: Request, exc: GeminiError):
    """The model failed after one retry and the fallback model."""
    logger.warning("Gemini unavailable")
    quota = "RESOURCE_EXHAUSTED" in str(exc)
    detail = "The Gemini API quota is used up." if quota else "The language model is not responding."
    return JSONResponse(status_code=503, content={"detail": f"{detail} Please try again later."})


@app.exception_handler(SecondBrainError)
async def secondbrain_exception_handler(request: Request, exc: SecondBrainError):
    logger.error(f"SecondBrainError caught: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": {
                "type": exc.__class__.__name__,
                "message": str(exc)
            }
        }
    )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    if isinstance(exc, (StarletteHTTPException, RequestValidationError)):
        raise exc
    logger.exception("Unexpected error caught globally")
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": {
                "type": "InternalServerError",
                "message": "An unexpected error occurred."
            }
        }
    )

@app.get("/healthz")
async def healthz():
    return {"status": "ok"}


# Web UI. Mounted last so every API route above takes precedence over the static files.
from pathlib import Path
from fastapi.staticfiles import StaticFiles

class NoCacheStaticFiles(StaticFiles):
    """Always revalidate (ETag still applies), so UI edits show up without a hard refresh."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


app.mount("/", NoCacheStaticFiles(directory=Path(__file__).parent / "web", html=True), name="web")
