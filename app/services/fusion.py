"""Fusion engine: combine evidence signals into one honest probability.

When the ML detector produced a score it is the dominant signal
(80% of the blend); provenance/metadata/pixel heuristics are supporting
evidence (20%). A decisive provenance declaration (e.g. Content
Credentials stating AI generation, or a generator fingerprint) can
still override upward, because a signed declaration beats a statistical
guess. Without an ML score, heuristics are weighted as before and weak
total evidence is shrunk toward 0.5 so the verdict lands on
"inconclusive" instead of pretending to know.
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
LIKELY_REAL_THRESHOLD = 0.35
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

    ml_signal = next((s for s in scored if s.name == "ml_classifier"), None)
    if ml_signal is not None:
        supporting = [s for s in scored if s is not ml_signal]
        supporting_weight = sum(s.weight for s in supporting)
        if supporting and supporting_weight > 0:
            supporting_score = (
                sum(s.score * s.weight for s in supporting) / supporting_weight
            )
            probability = 0.8 * ml_signal.score + 0.2 * supporting_score
        else:
            probability = ml_signal.score
        # Decisive provenance (signed AI declaration / generator
        # fingerprint) overrides a statistical model score upward.
        decisive = [
            s
            for s in supporting
            if s.category in {"provenance", "metadata"}
            and s.score is not None
            and s.score >= 0.95
            and s.weight >= 4.0
        ]
        if decisive:
            probability = max(probability, 0.93)
    else:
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
