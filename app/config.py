from pydantic import BaseSettings
from typing import Optional
from dotenv import load_dotenv
import os

load_dotenv()


class Settings(BaseSettings):
    GCP_PROJECT_ID: str
    GCP_REGION: str = "us-central1"
    GCS_BUCKET_NAME: str
    VERTEX_MODEL_NAME: str

    class Config:
        env_file = ".env"


settings = Settings(
    GCP_PROJECT_ID=os.getenv("GCP_PROJECT_ID", ""),
    GCP_REGION=os.getenv("GCP_REGION", "us-central1"),
    GCS_BUCKET_NAME=os.getenv("GCS_BUCKET_NAME", ""),
    VERTEX_MODEL_NAME=os.getenv("VERTEX_MODEL_NAME", "")
)
