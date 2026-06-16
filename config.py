from pydantic_settings import BaseSettings
from functools import lru_cache
from typing import List, Optional


class Settings(BaseSettings):
    APP_NAME: str = "SleepOncAI"
    VERSION: str = "0.1.0"
    DEBUG: bool = False

    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    STREAMLIT_PORT: int = 8501

    DATA_DIR: str = "data"
    RAW_DATA_DIR: str = "data/raw"
    PROCESSED_DATA_DIR: str = "data/processed"
    EXTERNAL_DATA_DIR: str = "data/external"

    MODELS_DIR: str = "models"
    ARTIFACTS_DIR: str = "models/artifacts"
    CHECKPOINTS_DIR: str = "models/checkpoints"

    LOG_LEVEL: str = "INFO"
    RANDOM_SEED: int = 42

    ALLOWED_ORIGINS: List[str] = ["*"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    return Settings()