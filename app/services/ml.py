"""ML classifier interface.

The skeleton deliberately ships a stub that returns NO score. Faking an ML
probability would be dishonest; the real model (e.g. a UnivFD/CLIP-based
detector exported to ONNX) plugs in here in the next phase and is recorded
in the model_versions table.
"""

from dataclasses import dataclass
from typing import Protocol


@dataclass
class MLPrediction:
    ai_probability: float  # calibrated P(AI-generated) in [0, 1]
    model_name: str
    model_version: str
    detail: str = ""


class MLClassifier(Protocol):
    configured: bool

    def predict(self, data: bytes, content_type: str) -> MLPrediction | None: ...


class StubMLClassifier:
    """Placeholder until a real detector model is integrated."""

    configured = False

    def predict(self, data: bytes, content_type: str) -> MLPrediction | None:
        return None


def get_ml_classifier() -> MLClassifier:
    # TODO(next phase): load the active ONNX/PyTorch detector here,
    # selected via the model_versions table / MODEL_PATH env var.
    return StubMLClassifier()
