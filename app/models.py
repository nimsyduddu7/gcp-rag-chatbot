from pydantic import BaseModel
from typing import List


class UploadResponse(BaseModel):
    message: str
    gcs_uri: str
    chunks: int


class AskRequest(BaseModel):
    question: str


class AskResponse(BaseModel):
    answer: str
    retrieved_chunks: List[str]
