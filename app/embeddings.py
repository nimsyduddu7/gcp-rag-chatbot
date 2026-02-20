from typing import List
import os
import google.auth
from google.auth.transport.requests import Request
import requests
import logging
import numpy as np
import faiss
import json

from .config import settings

logger = logging.getLogger("embeddings")


def _get_bearer_token() -> str:
    creds, _ = google.auth.default()
    if not creds.valid:
        creds.refresh(Request())
    return creds.token


def generate_embeddings(texts: List[str]) -> List[List[float]]:
    """Generate embeddings using Vertex AI embedding endpoint via REST.

    Returns list of float vectors (one per input text).
    """
    if not texts:
        return []

    token = _get_bearer_token()
    endpoint = f"https://{settings.GCP_REGION}-aiplatform.googleapis.com/v1/projects/{settings.GCP_PROJECT_ID}/locations/{settings.GCP_REGION}/publishers/google/models/{settings.VERTEX_MODEL_NAME}:embed"

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }

    body = {"instances": texts}
    resp = requests.post(endpoint, headers=headers, json=body, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    # Vertex embeddings response shape may vary; try common keys
    embeddings = []
    if "embeddings" in data:
        for item in data["embeddings"]:
            embeddings.append(item.get("embedding") or item)
    elif "predictions" in data:
        for item in data["predictions"]:
            embeddings.append(item.get("embedding") or item)
    else:
        # try items directly
        for item in data.get("instances", []):
            embeddings.append(item.get("embedding") or item)

    return embeddings


class FAISSStore:
    def __init__(self, index_path: str = "data/index.faiss", meta_path: str = "data/metadata.json"):
        self.index_path = index_path
        self.meta_path = meta_path
        self.index = None
        self.metadata = []

    def build(self, embeddings: List[List[float]], chunks: List[str]):
        import numpy as _np

        if not embeddings:
            raise ValueError("No embeddings provided")

        dim = len(embeddings[0])
        arr = _np.array(embeddings, dtype="float32")
        self.index = faiss.IndexFlatL2(dim)
        self.index.add(arr)
        faiss.write_index(self.index, self.index_path)

        self.metadata = [{"id": i, "text": chunks[i]} for i in range(len(chunks))]
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)

    def search(self, query_embedding: List[float], top_k: int = 5):
        import numpy as _np

        if not os.path.exists(self.index_path) or not os.path.exists(self.meta_path):
            return []

        if self.index is None:
            self.index = faiss.read_index(self.index_path)
            with open(self.meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        q = _np.array([query_embedding], dtype="float32")
        distances, indices = self.index.search(q, top_k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            meta = self.metadata[idx]
            results.append({"score": float(dist), "text": meta["text"], "id": meta["id"]})
        return results
