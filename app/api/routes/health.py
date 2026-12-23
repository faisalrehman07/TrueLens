from fastapi import APIRouter

from app.core.config import get_settings
from app.schemas.scan import HealthOut
from app.services.ml import get_ml_classifier

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    settings = get_settings()
    return HealthOut(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        queue_mode=settings.queue_mode,
        ml_classifier_configured=get_ml_classifier().configured,
    )
