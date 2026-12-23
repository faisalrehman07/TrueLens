"""Shared API dependencies: database session and API-key auth."""

from datetime import datetime, timezone

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import hash_api_key
from app.db.models import ApiKey, User
from app.db.session import get_db


def get_current_user(
    db: Session = Depends(get_db),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> User | None:
    """Resolve the caller from an API key.

    - API_KEY_REQUIRED=false (dev): anonymous access is allowed, but a
      supplied key must still be valid.
    - API_KEY_REQUIRED=true (prod): a valid, active key is mandatory.
    """
    settings = get_settings()
    if not x_api_key:
        if settings.api_key_required:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing X-API-Key header.",
            )
        return None

    api_key = db.scalar(
        select(ApiKey).where(ApiKey.key_hash == hash_api_key(x_api_key))
    )
    now = datetime.now(timezone.utc)
    if (
        api_key is None
        or not api_key.is_active
        or (api_key.expires_at is not None and api_key.expires_at < now)
        or not api_key.user.is_active
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or inactive API key.",
        )

    api_key.last_used_at = now
    db.commit()
    return api_key.user
