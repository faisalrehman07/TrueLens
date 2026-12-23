"""Scan endpoints: upload, history, detail, report, feedback."""

from datetime import datetime, timezone

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    UploadFile,
    status,
)
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.core.config import get_settings
from app.db.models import Feedback, Scan, User
from app.db.session import get_db
from app.schemas.scan import (
    FeedbackCreate,
    FeedbackOut,
    ReportOut,
    ScanListOut,
    ScanOut,
)
from app.services.analysis import UnsupportedMediaError
from app.services.scans import create_scan

router = APIRouter(prefix="/v1/scans", tags=["scans"])


def _get_visible_scan(db: Session, scan_id: str, user: User | None) -> Scan:
    scan = db.get(Scan, scan_id)
    if scan is None or (user is not None and scan.user_id not in (None, user.id)):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Scan not found."
        )
    return scan


@router.post("", response_model=ScanOut, status_code=status.HTTP_201_CREATED)
async def upload_scan(
    request: Request,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> Scan:
    settings = get_settings()
    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the {settings.max_upload_mb} MB upload limit.",
        )
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty."
        )
    try:
        return create_scan(
            db,
            filename=file.filename or "upload",
            data=data,
            user=user,
            ip_address=request.client.host if request.client else None,
        )
    except UnsupportedMediaError as exc:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, detail=str(exc)
        ) from exc


@router.get("", response_model=ScanListOut)
def list_scans(
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
) -> ScanListOut:
    query = select(Scan).order_by(Scan.created_at.desc())
    count_query = select(func.count()).select_from(Scan)
    if user is not None:
        query = query.where(Scan.user_id == user.id)
        count_query = count_query.where(Scan.user_id == user.id)
    total = db.scalar(count_query) or 0
    items = list(db.scalars(query.limit(limit).offset(offset)))
    return ScanListOut(
        items=[ScanOut.model_validate(item) for item in items],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{scan_id}", response_model=ScanOut)
def get_scan(
    scan_id: str,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> Scan:
    return _get_visible_scan(db, scan_id, user)


@router.get("/{scan_id}/report", response_model=ReportOut)
def get_report(
    scan_id: str,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> ReportOut:
    scan = _get_visible_scan(db, scan_id, user)
    return ReportOut(
        scan_id=scan.id,
        status=scan.status,
        verdict=scan.verdict,
        ai_probability=scan.ai_probability,
        summary=scan.summary,
        generated_at=datetime.now(timezone.utc),
        media=scan.media_asset,
        evidence=scan.evidence,
    )


@router.post(
    "/{scan_id}/feedback",
    response_model=FeedbackOut,
    status_code=status.HTTP_201_CREATED,
)
def submit_feedback(
    scan_id: str,
    payload: FeedbackCreate,
    db: Session = Depends(get_db),
    user: User | None = Depends(get_current_user),
) -> Feedback:
    scan = _get_visible_scan(db, scan_id, user)
    feedback = Feedback(
        scan_id=scan.id,
        user_id=user.id if user else None,
        is_correct=payload.is_correct,
        comment=payload.comment,
    )
    db.add(feedback)
    db.commit()
    db.refresh(feedback)
    return feedback
