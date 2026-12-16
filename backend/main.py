import logging
import os
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel

from backend import backend as medical_backend


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_PDF = (
    Path(__file__).resolve().parent
    / "defaults"
    / "default_simplified_report.pdf"
)

REPORT_DIR = Path(
    os.getenv("REPORT_STORAGE_DIR", "/tmp/medical_reports")
)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sessions = {}
sessions_lock = threading.Lock()

embedding_model = None
embedding_lock = threading.Lock()

MAX_PDF_SIZE = 25 * 1024 * 1024


class ChatRequest(BaseModel):
    report_id: str
    query: str


def get_embedding_model():
    global embedding_model

    with embedding_lock:
        if embedding_model is None:
            logger.info("Loading BGE embedding model...")
            embedding_model = medical_backend.HuggingFaceEmbedding(
                model_name="BAAI/bge-small-en-v1.5"
            )
            logger.info("BGE embedding model loaded.")

    return embedding_model


def register_pdf(pdf_path: Path, report_id: str, collection_name: str):
    model = get_embedding_model()

    collection, model = medical_backend.prepare_rag_chunks(
        str(pdf_path),
        collection_name=collection_name,
        embed_model=model,
    )

    with sessions_lock:
        sessions[report_id] = {
            "collection": collection,
            "embed_model": model,
            "filename": pdf_path.name,
        }


def load_default_pdf():
    if not DEFAULT_PDF.is_file():
        raise FileNotFoundError(
            f"Default simplified PDF not found: {DEFAULT_PDF}"
        )

    logger.info("Preparing default simplified PDF for RAG...")
    register_pdf(
        DEFAULT_PDF,
        report_id="default",
        collection_name="medical_default",
    )
    logger.info("Default RAG document is ready.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await run_in_threadpool(load_default_pdf)
    except Exception:
        logger.exception("Default RAG initialization failed.")

    yield


app = FastAPI(
    title="Medical Simplified RAG API",
    lifespan=lifespan,
)


@app.get("/health")
def health_check():
    with sessions_lock:
        default_loaded = "default" in sessions

    return {
        "status": "healthy",
        "service": "medical-simplified-backend",
        "default_rag_ready": default_loaded,
    }


@app.get("/api/rag/default")
def get_default_report():
    with sessions_lock:
        session = sessions.get("default")

    if session is None:
        raise HTTPException(
            status_code=503,
            detail="Default RAG document is not ready. Check backend logs.",
        )

    return {
        "report_id": "default",
        "filename": session["filename"],
        "message": "Default simplified report is ready for chat.",
    }


@app.post("/api/rag/upload")
async def upload_simplified_pdf(file: UploadFile = File(...)):
    filename = Path(file.filename or "").name

    if Path(filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Please upload an already-simplified PDF.",
        )

    pdf_bytes = await file.read()

    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="The PDF is empty.")

    if len(pdf_bytes) > MAX_PDF_SIZE:
        raise HTTPException(
            status_code=413,
            detail="PDF exceeds the 25 MB upload limit.",
        )

    if b"%PDF-" not in pdf_bytes[:1024]:
        raise HTTPException(
            status_code=400,
            detail="The uploaded file does not appear to be a valid PDF.",
        )

    report_id = uuid.uuid4().hex
    pdf_path = REPORT_DIR / f"{report_id}.pdf"

    try:
        pdf_path.write_bytes(pdf_bytes)

        await run_in_threadpool(
            register_pdf,
            pdf_path,
            report_id,
            f"medical_report_{report_id}",
        )

        logger.info("RAG document registered: %s", report_id)

        return {
            "report_id": report_id,
            "filename": filename,
            "message": "Simplified PDF uploaded and indexed successfully.",
        }

    except Exception:
        pdf_path.unlink(missing_ok=True)
        logger.exception("Simplified PDF RAG indexing failed.")
        raise HTTPException(
            status_code=500,
            detail="Could not prepare this PDF for RAG. Check backend logs.",
        )


@app.post("/api/chat")
async def chat(request: ChatRequest):
    if not request.query.strip():
        raise HTTPException(
            status_code=400,
            detail="Please enter a question.",
        )

    with sessions_lock:
        session = sessions.get(request.report_id)

    if session is None:
        raise HTTPException(
            status_code=404,
            detail="Document session not found. Please upload the PDF again.",
        )

    try:
        answer = await run_in_threadpool(
            medical_backend.run_medical_rag,
            session["collection"],
            session["embed_model"],
            request.query,
        )

        return {"answer": answer}

    except Exception:
        logger.exception("Medical RAG request failed.")
        raise HTTPException(
            status_code=500,
            detail="Unable to answer the question. Check backend logs.",
        )
