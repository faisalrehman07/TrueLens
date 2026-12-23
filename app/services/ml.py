"""ML classifier: real pretrained AI-vs-real image detector (ONNX).

Default model: ``empiriolabsai/ai-image-detector`` (Apache-2.0), a
ConvNeXtV2 image classifier fine-tuned to distinguish real photographs
from AI-generated images, run locally with ONNX Runtime on CPU.
Labels are ``real`` / ``ai_generated`` (read from the model's own
config.json at load time, never hard-coded assumptions about order).

Design rules:
- Lazy loading: the model (226 MB INT8 ONNX) is downloaded from
  Hugging Face on first use and cached; importing this module is cheap.
- Graceful fallback: if ML is disabled, the optional dependencies
  (onnxruntime/numpy/huggingface-hub, see requirements-ml.txt) are
  missing, or the download/load/inference fails, ``predict`` returns
  ``None`` and the scan honestly reports that the ML check produced
  no score. A score is never faked.
- Thread-safe: model loading is lock-guarded; ONNX Runtime sessions
  are safe to run concurrently.
"""

from __future__ import annotations

import io
import json
import logging
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "empiriolabsai/ai-image-detector"
DEFAULT_MODEL_FILE = "onnx/model_quantized.onnx"
# Pin the exact revision evaluated for this integration so behaviour
# does not silently change when the upstream repo updates.
DEFAULT_MODEL_REVISION = "d60fa17e286aaddf4e51fb1eeb82db2ecdf8f0ce"
DEFAULT_IMAGE_SIZE = 384
_IMAGE_MEAN = (0.485, 0.456, 0.406)
_IMAGE_STD = (0.229, 0.224, 0.225)

_AI_LABEL_HINTS = ("ai", "fake", "generated", "synthetic", "artificial")
_REAL_LABEL_HINTS = ("real", "human", "authentic", "natural", "photo")


@dataclass
class MLPrediction:
    ai_probability: float  # P(AI-generated) in [0, 1]
    model_name: str
    model_version: str
    detail: str = ""
    labels: dict[str, float] = field(default_factory=dict)


class MLClassifier(Protocol):
    configured: bool

    def predict(self, data: bytes, content_type: str) -> MLPrediction | None: ...


class StubMLClassifier:
    """No-score classifier used when ML is disabled/unavailable."""

    configured = False

    def __init__(self, reason: str = "ML classifier is disabled.") -> None:
        self.reason = reason

    def predict(self, data: bytes, content_type: str) -> MLPrediction | None:
        return None


def _is_ai_label(label: str) -> bool:
    text = label.strip().lower()
    if any(hint in text for hint in _REAL_LABEL_HINTS):
        return False
    return any(hint in text for hint in _AI_LABEL_HINTS)


def ai_probability_from_logits(
    logits: list[float], id2label: dict[int, str]
) -> tuple[float, dict[str, float]]:
    """Map raw model logits to P(AI-generated) using the model's labels.

    Handles the common shapes: a single logit (sigmoid, positive class
    is AI-generated) and multi-class logits (softmax; probabilities of
    all AI-ish labels are summed). Raises ValueError if no label can be
    recognised as the AI class, so a misconfigured model fails loudly
    in logs instead of silently inverting the score.
    """
    if not logits:
        raise ValueError("Model returned no logits.")
    if len(logits) == 1:
        probability = 1.0 / (1.0 + math.exp(-logits[0]))
        return probability, {"ai_generated": probability, "real": 1.0 - probability}

    peak = max(logits)
    exps = [math.exp(value - peak) for value in logits]
    total = sum(exps)
    probabilities = [value / total for value in exps]

    labels: dict[str, float] = {}
    ai_probability = 0.0
    recognised = False
    for index, probability in enumerate(probabilities):
        label = str(id2label.get(index, f"label_{index}"))
        labels[label] = round(probability, 6)
        if _is_ai_label(label):
            ai_probability += probability
            recognised = True
    if not recognised:
        raise ValueError(f"No AI-class label recognised in id2label={id2label!r}")
    return max(0.0, min(1.0, ai_probability)), labels


def preprocess_image(data: bytes, image_size: int = DEFAULT_IMAGE_SIZE):
    """Decode + preprocess an image into an NCHW float32 numpy array.

    Matches the model's preprocessor_config.json: resize so the
    shortest edge is image_size/0.875, centre-crop to image_size,
    rescale to [0, 1], normalise with ImageNet mean/std.
    """
    import numpy as np
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        rgb = image.convert("RGB")
    width, height = rgb.size
    target_shortest = round(image_size / 0.875)
    scale = target_shortest / min(width, height)
    resized = rgb.resize(
        (max(image_size, round(width * scale)), max(image_size, round(height * scale))),
        Image.BILINEAR,
    )
    left = (resized.width - image_size) // 2
    top = (resized.height - image_size) // 2
    cropped = resized.crop((left, top, left + image_size, top + image_size))

    array = np.asarray(cropped, dtype=np.float32) / 255.0
    mean = np.array(_IMAGE_MEAN, dtype=np.float32)
    std = np.array(_IMAGE_STD, dtype=np.float32)
    array = (array - mean) / std
    return np.ascontiguousarray(array.transpose(2, 0, 1)[np.newaxis, ...])


class OnnxMLClassifier:
    """Lazy-loading ONNX Runtime classifier (CPU by default)."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        model_file: str = DEFAULT_MODEL_FILE,
        revision: str = DEFAULT_MODEL_REVISION,
        cache_dir: str = "./storage/model-cache",
        device: str = "cpu",
        local_path: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.model_file = model_file
        self.revision = revision or None
        self.cache_dir = cache_dir
        self.device = device.lower()
        self.local_path = local_path
        self._session = None
        self._input_name: str | None = None
        self._id2label: dict[int, str] = {0: "real", 1: "ai_generated"}
        self._image_size = DEFAULT_IMAGE_SIZE
        self._load_failed = False
        self._lock = threading.Lock()

    @property
    def configured(self) -> bool:
        # Configured = enabled and not known-broken. The model itself
        # loads lazily on first prediction, so /health stays fast.
        return not self._load_failed

    @property
    def model_version(self) -> str:
        revision = (self.revision or "main")[:12]
        return f"{Path(self.model_file).name}@{revision}"

    def _resolve_model_path(self) -> str:
        if self.local_path:
            if not Path(self.local_path).is_file():
                raise FileNotFoundError(f"ML_LOCAL_PATH not found: {self.local_path}")
            return self.local_path
        from huggingface_hub import hf_hub_download

        # config.json carries id2label + image_size; fetch it alongside
        # the weights so label semantics come from the model itself.
        try:
            config_path = hf_hub_download(
                self.model_id,
                "config.json",
                revision=self.revision,
                cache_dir=self.cache_dir,
            )
            config = json.loads(Path(config_path).read_text(encoding="utf-8"))
            if isinstance(config.get("id2label"), dict):
                self._id2label = {
                    int(k): str(v) for k, v in config["id2label"].items()
                }
            if isinstance(config.get("image_size"), int):
                self._image_size = config["image_size"]
        except Exception:
            logger.warning(
                "Could not read model config.json; using default labels",
                exc_info=True,
            )
        return hf_hub_download(
            self.model_id,
            self.model_file,
            revision=self.revision,
            cache_dir=self.cache_dir,
        )

    def _ensure_loaded(self) -> bool:
        if self._session is not None:
            return True
        if self._load_failed:
            return False
        with self._lock:
            if self._session is not None:
                return True
            if self._load_failed:
                return False
            try:
                import onnxruntime as ort

                model_path = self._resolve_model_path()
                providers = ["CPUExecutionProvider"]
                if self.device == "cuda":
                    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                self._session = ort.InferenceSession(
                    model_path,
                    sess_options=ort.SessionOptions(),
                    providers=providers,
                )
                self._input_name = self._session.get_inputs()[0].name
                logger.info(
                    "ML detector loaded: %s (%s) providers=%s",
                    self.model_id,
                    self.model_version,
                    self._session.get_providers(),
                )
                return True
            except Exception:
                self._load_failed = True
                logger.exception(
                    "ML detector failed to load (%s); scans will report "
                    "no ML score. Install requirements-ml.txt and check "
                    "network/cache settings.",
                    self.model_id,
                )
                return False

    def predict(self, data: bytes, content_type: str) -> MLPrediction | None:
        if not content_type.startswith("image/"):
            return None  # Image model; video frames are a later phase.
        if not self._ensure_loaded():
            return None
        try:
            tensor = preprocess_image(data, self._image_size)
            outputs = self._session.run(None, {self._input_name: tensor})
            logits = [float(value) for value in outputs[0][0]]
            ai_probability, labels = ai_probability_from_logits(
                logits, self._id2label
            )
        except Exception:
            logger.exception("ML inference failed; returning no ML score")
            return None
        return MLPrediction(
            ai_probability=round(ai_probability, 6),
            model_name=self.model_id,
            model_version=self.model_version,
            detail=(
                f"ML detector {self.model_id} estimates "
                f"{ai_probability:.0%} probability this image is AI-generated."
            ),
            labels=labels,
        )


_classifier: MLClassifier | None = None
_classifier_lock = threading.Lock()


def get_ml_classifier() -> MLClassifier:
    """Return the process-wide classifier (singleton, lazy model load)."""
    global _classifier
    if _classifier is not None:
        return _classifier
    with _classifier_lock:
        if _classifier is not None:
            return _classifier
        from app.core.config import get_settings

        settings = get_settings()
        if not settings.ml_enabled:
            _classifier = StubMLClassifier(
                "ML classifier is disabled (ML_ENABLED=false)."
            )
        else:
            _classifier = OnnxMLClassifier(
                model_id=settings.ml_model_id,
                model_file=settings.ml_model_file,
                revision=settings.ml_model_revision,
                cache_dir=settings.ml_cache_dir,
                device=settings.ml_device,
                local_path=settings.ml_local_path,
            )
        return _classifier


def reset_ml_classifier() -> None:
    """Drop the cached classifier (tests / config changes)."""
    global _classifier
    with _classifier_lock:
        _classifier = None
