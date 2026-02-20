from typing import List, Tuple
import logging
from .embeddings import generate_embeddings, FAISSStore, _get_bearer_token
from .config import settings
import requests

logger = logging.getLogger("rag")


class RAG:
    def __init__(self):
        self.store = FAISSStore()

    def build_index(self, chunks: List[str]):
        emb = generate_embeddings(chunks)
        if not emb:
            raise RuntimeError("Failed to generate embeddings")
        self.store.build(emb, chunks)

    def _call_vertex_generate(self, prompt: str) -> str:
        token = _get_bearer_token()
        endpoint = f"https://{settings.GCP_REGION}-aiplatform.googleapis.com/v1/projects/{settings.GCP_PROJECT_ID}/locations/{settings.GCP_REGION}/publishers/google/models/{settings.VERTEX_MODEL_NAME}:predict"
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        }
        body = {"instances": [{"content": prompt}], "parameters": {"temperature": 0.0}}
        resp = requests.post(endpoint, headers=headers, json=body, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        # Try common keys
        if "predictions" in data and data["predictions"]:
            # prediction might be dict with 'content' or 'text'
            p = data["predictions"][0]
            return p.get("content") or p.get("text") or str(p)
        # fallback
        return str(data)

    def ask(self, question: str) -> Tuple[str, List[str]]:
        # embed the question
        q_emb = generate_embeddings([question])
        if not q_emb:
            raise RuntimeError("Failed to embed query")

        results = self.store.search(q_emb[0], top_k=5)
        retrieved_texts = [r["text"] for r in results]

        if not retrieved_texts:
            return "Not found in provided documents.", []

        context = "\n\n".join(retrieved_texts)
        prompt = (
            "You are a helpful AI assistant.\n"
            "Answer ONLY using the provided context.\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{question}\n"
        )

        answer = self._call_vertex_generate(prompt)
        return answer, retrieved_texts
