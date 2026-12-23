"""ML detector tests: label mapping, fusion dominance, fallback.

These use fake/mocked classifiers only — no model download — so CI
stays fast and deterministic. Real-model inference is verified
separately with scripts/benchmark.py against labelled images.
"""

import io
import math

import pytest
from PIL import Image

from app.services.fusion import Signal, fuse
from app.services.ml import (
    OnnxMLClassifier,
    StubMLClassifier,
    ai_probability_from_logits,
    preprocess_image,
)


def _signal(name, score, weight=1.0, category="metadata"):
    return Signal(
        name=name,
        category=category,
        score=score,
        weight=weight,
        direction="neutral",
        detail="test",
    )


# --- label -> ai_probability mapping ---------------------------------------

def test_label_mapping_real_ai_order():
    probability, labels = ai_probability_from_logits(
        [2.0, -1.0], {0: "real", 1: "ai_generated"}
    )
    assert probability == pytest.approx(1 / (1 + math.exp(3.0)), abs=1e-6)
    assert labels["real"] > labels["ai_generated"]


def test_label_mapping_reversed_order_not_inverted():
    # Same logits, labels swapped: probability must flip, proving the
    # mapping follows label semantics rather than index position.
    probability, _ = ai_probability_from_logits(
        [2.0, -1.0], {0: "ai_generated", 1: "real"}
    )
    assert probability > 0.9


def test_label_mapping_ai_hum_labels():
    probability, _ = ai_probability_from_logits(
        [-3.0, 3.0], {0: "ai", 1: "hum"}
    )
    assert probability < 0.01


def test_label_mapping_single_logit_sigmoid():
    probability, labels = ai_probability_from_logits([0.0], {0: "ai_generated"})
    assert probability == pytest.approx(0.5)
    assert labels["real"] == pytest.approx(0.5)


def test_label_mapping_unknown_labels_raise():
    with pytest.raises(ValueError):
        ai_probability_from_logits([1.0, 2.0], {0: "cat", 1: "dog"})


# --- preprocessing ----------------------------------------------------------

def test_preprocess_shape_and_dtype():
    pytest.importorskip("numpy")
    buffer = io.BytesIO()
    Image.new("RGB", (800, 600), (120, 80, 40)).save(buffer, format="JPEG")
    tensor = preprocess_image(buffer.getvalue(), image_size=384)
    assert tensor.shape == (1, 3, 384, 384)
    assert tensor.dtype.name == "float32"


# --- fallback behaviour ------------------------------------------------------

def test_stub_returns_no_score():
    classifier = StubMLClassifier()
    assert classifier.configured is False
    assert classifier.predict(b"whatever", "image/png") is None


def test_onnx_classifier_missing_local_path_falls_back():
    classifier = OnnxMLClassifier(local_path="/nonexistent/model.onnx")
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buffer, format="PNG")
    # Load failure must degrade to "no score", never raise or fake one.
    assert classifier.predict(buffer.getvalue(), "image/png") is None
    assert classifier.configured is False


def test_onnx_classifier_ignores_video():
    classifier = OnnxMLClassifier(local_path="/nonexistent/model.onnx")
    assert classifier.predict(b"video-bytes", "video/mp4") is None


# --- fusion: ML dominant, provenance override, inconclusive zone -----------

def test_fusion_ml_dominant_over_heuristics():
    result = fuse(
        [
            _signal("ml_classifier", 0.95, weight=6.0, category="ml_model"),
            _signal("exif_camera", 0.18, weight=2.0),
            _signal("pixel_noise", 0.35, weight=0.7, category="pixel_analysis"),
        ]
    )
    assert result.verdict == "likely_ai"
    assert result.ai_probability >= 0.75


def test_fusion_ml_real_not_overridden_by_weak_heuristics():
    result = fuse(
        [
            _signal("ml_classifier", 0.04, weight=6.0, category="ml_model"),
            _signal("exif_camera", 0.58, weight=0.5),
            _signal("dimensions", 0.62, weight=0.5),
        ]
    )
    assert result.verdict == "likely_real"
    assert result.ai_probability <= 0.35


def test_fusion_ml_mid_score_stays_inconclusive():
    result = fuse(
        [
            _signal("ml_classifier", 0.55, weight=6.0, category="ml_model"),
            _signal("exif_camera", 0.5, weight=0.3),
        ]
    )
    assert result.verdict == "inconclusive"


def test_fusion_decisive_provenance_overrides_ml():
    result = fuse(
        [
            _signal("ml_classifier", 0.10, weight=6.0, category="ml_model"),
            _signal("content_credentials", 0.98, weight=5.0, category="provenance"),
        ]
    )
    assert result.verdict == "likely_ai"
    assert result.ai_probability >= 0.93


def test_fusion_without_ml_shrinks_weak_evidence():
    result = fuse([_signal("exif_camera", 0.58, weight=0.5)])
    assert result.verdict == "inconclusive"
