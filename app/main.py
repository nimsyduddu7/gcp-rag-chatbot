from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import shutil
import os
import uuid
import logging

from .config import settings
from .models import UploadResponse, AskRequest, AskResponse
from .rag import RAG
from ingestion.process_pdf import process_pdf

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gcp-rag-chatbot")

app = FastAPI(title="gcp-rag-chatbot")

# ensure data dir
os.makedirs("data", exist_ok=True)

rag = RAG()


@app.get("/health")
def health():
    return JSONResponse({"status": "ok"})


@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    temp_filename = f"/tmp/{uuid.uuid4().hex}.pdf"
    with open(temp_filename, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # Upload to GCS
    try:
        from google.cloud import storage
        client = storage.Client()
        bucket = client.bucket(settings.GCS_BUCKET_NAME)
        blob = bucket.blob(file.filename)
        blob.upload_from_filename(temp_filename)
        gcs_uri = f"gs://{settings.GCS_BUCKET_NAME}/{file.filename}"
        logger.info("Uploaded %s to %s", file.filename, gcs_uri)
    except Exception as e:
        logger.exception("Failed to upload to GCS")
        raise HTTPException(status_code=500, detail=f"GCS upload failed: {e}")

    # Process PDF -> chunks
    try:
        chunks = process_pdf(temp_filename)
        logger.info("Extracted %d chunks", len(chunks))
    except Exception as e:
        logger.exception("Failed to process PDF")
        raise HTTPException(status_code=500, detail=f"PDF processing failed: {e}")

    # Generate embeddings and build index
    try:
        rag.build_index(chunks)
    except Exception as e:
        logger.exception("Failed to build index")
        raise HTTPException(status_code=500, detail=f"Index build failed: {e}")

    return UploadResponse(message="Uploaded and indexed", gcs_uri=gcs_uri, chunks=len(chunks))


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    try:
        answer, retrieved = rag.ask(request.question)
        return AskResponse(answer=answer, retrieved_chunks=retrieved)
    except Exception as e:
        logger.exception("RAG ask failed")
        raise HTTPException(status_code=500, detail=str(e))
