# gcp-rag-chatbot

Simple Retrieval-Augmented Generation (RAG) chatbot using Google Cloud (Vertex AI) and FAISS.

Architecture (simple):

PDFs -> Google Cloud Storage
  └─ ingestion/process_pdf.py (extract & chunk)
Chunks -> Vertex AI embeddings -> FAISS index (local)
  └─ app/embeddings.py
User question -> retrieve top chunks -> Vertex AI (Gemini) generation -> answer
  └─ app/rag.py

Quickstart

1. Clone repo

2. Create .env from .env.example and fill values:

   GCP_PROJECT_ID, GCP_REGION, GCS_BUCKET_NAME, VERTEX_MODEL_NAME

3. Enable Vertex AI API and create a service account with appropriate roles.

4. Install dependencies (recommended in virtualenv):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

5. Run locally:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8080
```

6. Example curl: upload a PDF

```bash
curl -X POST "http://localhost:8080/upload" -F "file=@/path/to/doc.pdf"
```

7. Ask a question:

```bash
curl -X POST "http://localhost:8080/ask" -H "Content-Type: application/json" -d '{"question":"What is this document about?"}'
```

Cloud Run deployment

Build and push container (example using gcloud):

```bash
gcloud builds submit --tag gcr.io/$GCP_PROJECT_ID/gcp-rag-chatbot
gcloud run deploy gcp-rag-chatbot --image gcr.io/$GCP_PROJECT_ID/gcp-rag-chatbot --platform managed --region $GCP_REGION --allow-unauthenticated
```

How to enable Vertex AI API

1. In Google Cloud Console, navigate to APIs & Services -> Library
2. Search for "Vertex AI" and enable it

How to create GCS bucket

```bash
gsutil mb -l $GCP_REGION gs://$GCS_BUCKET_NAME
```

Notes

- This project uses the Vertex AI REST endpoints for embeddings and text generation. Ensure the service account used by the runtime has the necessary scopes and roles (Vertex AI User, Storage Object Admin for uploads).
- Index and metadata are written to the `data/` folder locally (`data/index.faiss`, `data/metadata.json`).

Example response (ask):

```
{
  "answer": "...",
  "retrieved_chunks": ["chunk1...","chunk2..."]
}
```
# gcp-rag-chatbot