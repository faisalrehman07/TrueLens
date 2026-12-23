"""Fusion engine: combine evidence signals into one honest probability.

Signals carry a score (P(AI-generated) contribution) and a weight reflecting
how trustworthy that signal is. Weak total evidence is shrunk toward 0.5 so
the verdict lands on "inconclusive" instead of pretending to know.
"""

from dataclasses import dataclass


@dataclass
class Signal:
    name: str
    category: str
    score: float | None  # None = check ran but produced no score
    weight: float
    direction: str  # supports_ai | supports_real | neutral
    detail: str
    data: dict | None = None


@dataclass
class FusionResult:
    ai_probability: float
    verdict: str  # likely_ai | inconclusive | likely_real
    summary: str
    total_weight: float


LIKELY_AI_THRESHOLD = 0.75
LIKELY_REAL_THRESHOLD = 0.30
# Total weight at which we trust the weighted average at face value.
FULL_CONFIDENCE_WEIGHT = 6.0


def fuse(signals: list[Signal]) -> FusionResult:
    scored = [s for s in signals if s.score is not None and s.weight > 0]
    total_weight = sum(s.weight for s in scored)

    if not scored or total_weight == 0:
        return FusionResult(
            ai_probability=0.5,
            verdict="inconclusive",
            summary="No usable evidence was found, so no judgement can be made.",
            total_weight=0.0,
        )

    weighted = sum(s.score * s.weight for s in scored) / total_weight
    confidence = min(1.0, total_weight / FULL_CONFIDENCE_WEIGHT)
    probability = 0.5 + (weighted - 0.5) * confidence
    probability = max(0.01, min(0.99, probability))

    if probability >= LIKELY_AI_THRESHOLD:
        verdict = "likely_ai"
        summary = (
            f"Strong signals suggest this media is AI-generated "
            f"({probability:.0%} AI likelihood)."
        )
    elif probability <= LIKELY_REAL_THRESHOLD:
        verdict = "likely_real"
        summary = (
            f"Signals are consistent with camera-captured media "
            f"({probability:.0%} AI likelihood)."
        )
    else:
        verdict = "inconclusive"
        summary = (
            f"Evidence is mixed or too weak for a confident judgement "
            f"({probability:.0%} AI likelihood)."
        )

    return FusionResult(
        ai_probability=round(probability, 4),
        verdict=verdict,
        summary=summary,
        total_weight=round(total_weight, 3),
    )
