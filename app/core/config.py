"""Application configuration, loaded from environment variables / .env."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "TrueLens API"
    app_version: str = "0.1.0"
    environment: str = "development"
    debug: bool = False

    # Comma-separated list of allowed CORS origins, or "*" for local dev.
    cors_origins: str = "*"

    # SQLite by default so the skeleton runs with zero setup.
    # Production example:
    # postgresql+psycopg://truelens:truelens@postgres:5432/truelens
    database_url: str = "sqlite:///./truelens.db"

    # "inline" runs analysis in-process (dev/tests).
    # "rq" enqueues jobs to Redis for the worker process (production).
    queue_mode: str = "inline"
    redis_url: str = "redis://localhost:6379/0"
    queue_name: str = "truelens"

    # "local" writes to disk; "s3" uses any S3-compatible store (AWS S3, MinIO, R2).
    storage_backend: str = "local"
    storage_local_dir: str = "./storage/uploads"
    s3_endpoint_url: str | None = None
    s3_bucket: str = "truelens-uploads"
    s3_access_key_id: str | None = None
    s3_secret_access_key: str | None = None
    s3_region: str = "us-east-1"

    max_upload_mb: int = 20

    # API-key auth. Keep False for local development; set True in production.
    api_key_required: bool = False

    # Simple in-memory limiter for the skeleton.
    # Production should move this to Redis so limits are shared across replicas.
    rate_limit_per_minute: int = 60

    log_level: str = "INFO"

    # ML detector (ONNX, CPU by default). Requires requirements-ml.txt.
    # The model downloads from Hugging Face on first scan and is cached
    # under ml_cache_dir. Set ml_enabled=false to run heuristics only.
    ml_enabled: bool = True
    ml_model_id: str = "empiriolabsai/ai-image-detector"
    ml_model_file: str = "onnx/model_quantized.onnx"
    ml_model_revision: str = "d60fa17e286aaddf4e51fb1eeb82db2ecdf8f0ce"
    ml_cache_dir: str = "./storage/model-cache"
    ml_device: str = "cpu"  # cpu | cuda (needs onnxruntime-gpu)
    ml_local_path: str | None = None  # optional local .onnx override

    @property
    def cors_origin_list(self) -> list[str]:
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
