"""Media validation and forensic signal extraction.

Signals produced here are deliberately transparent and explainable:
provenance markers, metadata, generator fingerprints, and a basic
pixel-noise statistic, plus the ML detector score from
app/services/ml.py (the dominant signal when available).
"""

import io
import logging
from dataclasses import dataclass

from PIL import Image, ImageFilter, ImageStat
from PIL.ExifTags import GPSTAGS, TAGS

from app.services.fusion import Signal
from app.services.ml import get_ml_classifier

logger = logging.getLogger(__name__)


class UnsupportedMediaError(ValueError):
    """Raised when an upload is not a supported image/video type."""


@dataclass
class DetectedMedia:
    media_kind: str  # image | video
    file_format: str  # jpeg | png | gif | webp | mp4 | mov | webm
    content_type: str
    extension: str


# Magic-byte signatures. We trust file content, not the declared
# Content-Type or filename extension.
_SIGNATURES: list[tuple[bytes, int, DetectedMedia]] = [
    (b"\xff\xd8\xff", 0, DetectedMedia("image", "jpeg", "image/jpeg", ".jpg")),
    (b"\x89PNG\r\n\x1a\n", 0, DetectedMedia("image", "png", "image/png", ".png")),
    (b"GIF87a", 0, DetectedMedia("image", "gif", "image/gif", ".gif")),
    (b"GIF89a", 0, DetectedMedia("image", "gif", "image/gif", ".gif")),
    (b"\x1a\x45\xdf\xa3", 0, DetectedMedia("video", "webm", "video/webm", ".webm")),
]


def detect_media(data: bytes) -> DetectedMedia:
    for magic, offset, detected in _SIGNATURES:
        if data[offset : offset + len(magic)] == magic:
            return detected
    # WebP: RIFF....WEBP
    if len(data) >= 12 and data[0:4] == b"RIFF" and data[8:12] == b"WEBP":
        return DetectedMedia("image", "webp", "image/webp", ".webp")
    # MP4/MOV: ....ftyp<brand>
    if len(data) >= 12 and data[4:8] == b"ftyp":
        brand = data[8:12].decode("ascii", errors="ignore").strip().lower()
        if brand.startswith("qt"):
            return DetectedMedia("video", "mov", "video/quicktime", ".mov")
        return DetectedMedia("video", "mp4", "video/mp4", ".mp4")
    raise UnsupportedMediaError(
        "Unsupported file type. Upload a JPEG, PNG, GIF, WebP image "
        "or an MP4, MOV, WebM video."
    )


# ---------------------------------------------------------------------------
# Signal extractors
# ---------------------------------------------------------------------------

_C2PA_AI_MARKERS = [
    b"trainedalgorithmicmedia",
    b"compositewithtrainedalgorithmicmedia",
]
_C2PA_MARKERS = [b"c2pa", b"content credentials", b"contentcredentials", b"urn:c2pa"]

_GENERATOR_FINGERPRINTS = [
    "midjourney",
    "dall-e",
    "dall·e",
    "stable diffusion",
    "stablediffusion",
    "comfyui",
    "automatic1111",
    "adobe firefly",
    "firefly",
    "google imagen",
    "imagen",
    "leonardo.ai",
    "ideogram",
    "runway gen",
    "pika labs",
    "openai sora",
    "flux.1",
    "black forest labs",
]

# Common output sizes of image generators.
_AI_TYPICAL_SIZES = {
    (512, 512),
    (768, 768),
    (1024, 1024),
    (1024, 1792),
    (1792, 1024),
    (832, 1216),
    (1216, 832),
    (1344, 768),
    (768, 1344),
}


def _c2pa_signal(data: bytes) -> Signal:
    lowered = data.lower()
    if any(marker in lowered for marker in _C2PA_AI_MARKERS):
        return Signal(
            name="content_credentials",
            category="provenance",
            score=0.98,
            weight=5.0,
            direction="supports_ai",
            detail="Content Credentials declare this media as AI-generated "
            "(trainedAlgorithmicMedia).",
            data={"c2pa_present": True, "declares_ai": True},
        )
    if any(marker in lowered for marker in _C2PA_MARKERS):
        return Signal(
            name="content_credentials",
            category="provenance",
            score=0.35,
            weight=1.0,
            direction="neutral",
            detail="Content Credentials markers are present but do not "
            "declare AI generation. Full manifest verification is not "
            "performed by this skeleton.",
            data={"c2pa_present": True, "declares_ai": False},
        )
    return Signal(
        name="content_credentials",
        category="provenance",
        score=None,
        weight=0.0,
        direction="neutral",
        detail="No Content Credentials found. Absence proves nothing: "
        "credentials are often stripped by platforms and screenshots.",
        data={"c2pa_present": False},
    )


def _fingerprint_signal(data: bytes) -> Signal:
    text = data[:2_000_000].decode("utf-8", errors="ignore").lower()
    hits = sorted({name for name in _GENERATOR_FINGERPRINTS if name in text})
    if hits:
        return Signal(
            name="generator_fingerprint",
            category="metadata",
            score=0.95,
            weight=4.0,
            direction="supports_ai",
            detail=f"Generator fingerprint found in file data: {', '.join(hits)}.",
            data={"matches": hits},
        )
    return Signal(
        name="generator_fingerprint",
        category="metadata",
        score=None,
        weight=0.0,
        direction="neutral",
        detail="No known generator fingerprint found in file data.",
        data={"matches": []},
    )


def _exif_signals(image: Image.Image) -> list[Signal]:
    signals: list[Signal] = []
    exif: dict[str, object] = {}
    gps_present = False
    try:
        raw_exif = image.getexif()
        for tag_id, value in raw_exif.items():
            tag = TAGS.get(tag_id, str(tag_id))
            if tag == "GPSInfo":
                # Privacy: record presence only, never GPS values.
                gps_present = bool(value)
                continue
            if isinstance(value, (str, int, float)):
                exif[tag] = value
        # GPS IFD lives behind a pointer in newer Pillow versions.
        try:
            gps_ifd = raw_exif.get_ifd(0x8825)
            if gps_ifd:
                gps_present = True
        except Exception:
            pass
    except Exception:
        logger.debug("EXIF parsing failed", exc_info=True)

    make = str(exif.get("Make", "")).strip()
    model = str(exif.get("Model", "")).strip()
    software = str(exif.get("Software", "")).strip()

    safe_exif = {
        k: v
        for k, v in exif.items()
        if k in {"Make", "Model", "Software", "DateTime", "DateTimeOriginal"}
    }
    safe_exif["gps_present"] = gps_present

    if make or model:
        camera = " ".join(part for part in [make, model] if part)
        signals.append(
            Signal(
                name="exif_camera",
                category="metadata",
                score=0.18,
                weight=2.0,
                direction="supports_real",
                detail=f"EXIF camera metadata present ({camera}).",
                data=safe_exif,
            )
        )
    elif exif:
        signals.append(
            Signal(
                name="exif_camera",
                category="metadata",
                score=0.5,
                weight=0.3,
                direction="neutral",
                detail="Some EXIF metadata is present, but no camera make/model.",
                data=safe_exif,
            )
        )
    else:
        signals.append(
            Signal(
                name="exif_camera",
                category="metadata",
                score=0.58,
                weight=0.5,
                direction="supports_ai",
                detail="No EXIF metadata. Common for AI outputs, but also for "
                "screenshots and platform-processed photos.",
                data=safe_exif,
            )
        )

    if software:
        signals.append(
            Signal(
                name="exif_software",
                category="metadata",
                score=0.55,
                weight=0.5,
                direction="neutral",
                detail=f"EXIF software tag present ({software}); the file was "
                "likely processed or exported by software.",
                data={"software": software},
            )
        )
    return signals


def _dimension_signal(width: int, height: int) -> Signal:
    if (width, height) in _AI_TYPICAL_SIZES:
        return Signal(
            name="dimensions",
            category="metadata",
            score=0.62,
            weight=0.5,
            direction="supports_ai",
            detail=f"Dimensions {width}x{height} match a common AI generator "
            "output size.",
            data={"width": width, "height": height},
        )
    return Signal(
        name="dimensions",
        category="metadata",
        score=0.45,
        weight=0.3,
        direction="neutral",
        detail=f"Dimensions {width}x{height} are not a typical generator "
        "output size.",
        data={"width": width, "height": height},
    )


def _noise_signal(image: Image.Image) -> Signal:
    """Basic pixel-noise statistic.

    Camera photos usually carry sensor noise; many AI renders are unusually
    smooth. This is a weak signal and is weighted accordingly.
    """
    gray = image.convert("L")
    gray.thumbnail((256, 256))
    blurred = gray.filter(ImageFilter.GaussianBlur(radius=1.5))
    # High-frequency residual = original - blurred.
    residual = Image.frombytes(
        "L",
        gray.size,
        bytes(
            max(0, min(255, a - b + 128))
            for a, b in zip(gray.tobytes(), blurred.tobytes())
        ),
    )
    noise_std = ImageStat.Stat(residual).stddev[0]

    if noise_std < 2.0:
        score, direction = 0.65, "supports_ai"
        detail = (
            f"Very low pixel noise (residual std {noise_std:.2f}); the image "
            "looks unusually smooth, which is common in AI renders."
        )
    elif noise_std > 6.0:
        score, direction = 0.35, "supports_real"
        detail = (
            f"Noticeable pixel noise (residual std {noise_std:.2f}), "
            "consistent with a camera sensor."
        )
    else:
        score, direction = 0.5, "neutral"
        detail = f"Pixel noise is in a neutral range (residual std {noise_std:.2f})."

    return Signal(
        name="pixel_noise",
        category="pixel_analysis",
        score=score,
        weight=0.7,
        direction=direction,
        detail=detail,
        data={"noise_residual_std": round(noise_std, 3)},
    )


def _ml_signal(data: bytes, content_type: str) -> Signal:
    classifier = get_ml_classifier()
    prediction = classifier.predict(data, content_type)
    if prediction is None:
        return Signal(
            name="ml_classifier",
            category="ml_model",
            score=None,
            weight=0.0,
            direction="neutral",
            detail="ML detector produced no score for this media (disabled, "
            "unavailable, or unsupported type), so the verdict is based "
            "only on provenance/metadata/pixel signals, which are weaker.",
            data={"configured": classifier.configured},
        )
    return Signal(
        name="ml_classifier",
        category="ml_model",
        score=prediction.ai_probability,
        weight=6.0,
        direction="supports_ai" if prediction.ai_probability >= 0.5 else "supports_real",
        detail=prediction.detail
        or f"{prediction.model_name} {prediction.model_version} scored this media.",
        data={
            "configured": True,
            "model_name": prediction.model_name,
            "model_version": prediction.model_version,
            "labels": prediction.labels,
        },
    )


@dataclass
class AnalysisOutcome:
    signals: list[Signal]
    width: int | None
    height: int | None


def analyze_media(data: bytes, detected: DetectedMedia) -> AnalysisOutcome:
    signals: list[Signal] = [_c2pa_signal(data), _fingerprint_signal(data)]
    width: int | None = None
    height: int | None = None

    if detected.media_kind == "image":
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                width, height = image.size
                signals.extend(_exif_signals(image))
                signals.append(_dimension_signal(width, height))
                signals.append(_noise_signal(image))
        except Exception:
            logger.warning("Image decoding failed during analysis", exc_info=True)
            signals.append(
                Signal(
                    name="image_decode",
                    category="pixel_analysis",
                    score=None,
                    weight=0.0,
                    direction="neutral",
                    detail="Image could not be decoded for pixel analysis.",
                )
            )
    else:
        signals.append(
            Signal(
                name="video_frames",
                category="pixel_analysis",
                score=None,
                weight=0.0,
                direction="neutral",
                detail="Video frame analysis is not implemented in this "
                "skeleton; only container-level signals were checked.",
            )
        )

    signals.append(_ml_signal(data, detected.content_type))
    return AnalysisOutcome(signals=signals, width=width, height=height)
