"""Scan lifecycle: create, store, analyse, persist result."""

import hashlib
import logging
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from app.db.models import (
    AnalysisResult,
    AuditLog,
    EvidenceSignal,
    MediaAsset,
    Scan,
    User,
)
from app.db.session import SessionLocal
from app.services.analysis import analyze_media, detect_media
from app.services.fusion import fuse
from app.services.queue import get_queue
from app.services.storage import get_storage

logger = logging.getLogger(__name__)

# Uploaded files should be purged by a cleanup job after this window.
UPLOAD_RETENTION = timedelta(hours=24)


def create_scan(
    db: Session,
    *,
    filename: str,
    data: bytes,
    user: User | None = None,
    ip_address: str | None = None,
) -> Scan:
    detected = detect_media(data)  # raises UnsupportedMediaError
    sha256 = hashlib.sha256(data).hexdigest()

    now = datetime.now(timezone.utc)
    storage_key = f"{now:%Y/%m}/{uuid.uuid4()}{detected.extension}"
    storage = get_storage()
    storage.save(storage_key, data, detected.content_type)

    asset = MediaAsset(
        owner_id=user.id if user else None,
        original_filename=filename or "upload",
        content_type=detected.content_type,
        media_kind=detected.media_kind,
        file_format=detected.file_format,
        file_size_bytes=len(data),
        sha256=sha256,
        storage_backend=storage.backend_name,
        storage_key=storage_key,
        expires_at=now + UPLOAD_RETENTION,
    )
    db.add(asset)
    db.flush()

    scan = Scan(
        user_id=user.id if user else None,
        media_asset_id=asset.id,
        status="queued",
    )
    db.add(scan)
    db.add(
        AuditLog(
            user_id=user.id if user else None,
            action="scan.created",
            resource_type="scan",
            resource_id=scan.id,
            ip_address=ip_address,
            audit_metadata={"sha256": sha256, "media_kind": detected.media_kind},
        )
    )
    db.commit()
    db.refresh(scan)

    get_queue().enqueue(scan.id)
    db.refresh(scan)
    return scan


def process_scan(db: Session, scan: Scan) -> Scan:
    scan.status = "processing"
    db.commit()
    try:
        asset = scan.media_asset
        data = get_storage().read(asset.storage_key)
        detected = detect_media(data)
        outcome = analyze_media(data, detected)
        fusion = fuse(outcome.signals)

        if outcome.width and outcome.height:
            asset.width = outcome.width
            asset.height = outcome.height

        for signal in outcome.signals:
            db.add(
                EvidenceSignal(
                    scan_id=scan.id,
                    name=signal.name,
                    category=signal.category,
                    score=signal.score,
                    weight=signal.weight,
                    direction=signal.direction,
                    detail=signal.detail,
                    data=signal.data,
                )
            )

        db.add(
            AnalysisResult(
                scan_id=scan.id,
                ai_probability=fusion.ai_probability,
                verdict=fusion.verdict,
                summary=fusion.summary,
                raw_signals={
                    "total_weight": fusion.total_weight,
                    "signals": [
                        {
                            "name": s.name,
                            "category": s.category,
                            "score": s.score,
                            "weight": s.weight,
                            "direction": s.direction,
                            "detail": s.detail,
                            "data": s.data,
                        }
                        for s in outcome.signals
                    ],
                },
            )
        )

        scan.status = "completed"
        scan.verdict = fusion.verdict
        scan.ai_probability = fusion.ai_probability
        scan.summary = fusion.summary
        scan.completed_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(scan)
        logger.info("Scan %s completed: %s", scan.id, fusion.verdict)
        return scan
    except Exception as exc:
        logger.exception("Scan %s failed", scan.id)
        db.rollback()
        scan.status = "failed"
        scan.error = str(exc)
        db.commit()
        db.refresh(scan)
        return scan


def process_scan_by_id(scan_id: str) -> None:
    """Entry point used by the inline queue and the RQ worker."""
    db = SessionLocal()
    try:
        scan = db.get(Scan, scan_id)
        if scan is None:
            logger.warning("Scan %s not found; skipping", scan_id)
            return
        process_scan(db, scan)
    finally:
        db.close()
