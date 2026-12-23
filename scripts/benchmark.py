"""Benchmark the ML detector on your own labelled images.

Usage:
    pip install -r requirements.txt -r requirements-ml.txt
    python scripts/benchmark.py path/to/dataset
    python scripts/benchmark.py path/to/dataset --threshold 0.5 --csv results.csv

Dataset layout (folder names are the ground-truth labels):
    dataset/
      real/   <- camera photos
      ai/     <- AI-generated images   (also accepts: fake/, generated/)

Reports per-image AI probability, accuracy, confusion matrix, and
false-positive/false-negative rates at the chosen threshold. This is
the honest way to judge the detector: on images like the ones you
actually care about, including compressed/resized copies.
"""

from __future__ import annotations

import argparse
import csv
import mimetypes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services.ml import OnnxMLClassifier  # noqa: E402
from app.core.config import get_settings  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
AI_DIRS = ("ai", "fake", "generated", "ai_generated")
REAL_DIRS = ("real", "human", "authentic")


def collect(root: Path) -> list[tuple[Path, int]]:
    items: list[tuple[Path, int]] = []
    for names, label in ((REAL_DIRS, 0), (AI_DIRS, 1)):
        for name in names:
            folder = root / name
            if folder.is_dir():
                items.extend(
                    (path, label)
                    for path in sorted(folder.rglob("*"))
                    if path.suffix.lower() in IMAGE_EXTENSIONS
                )
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Folder with real/ and ai/ subfolders")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="AI probability at/above which an image counts as AI (default 0.5)")
    parser.add_argument("--csv", type=Path, default=None, help="Optional per-image CSV output")
    args = parser.parse_args()

    items = collect(args.dataset)
    if not items:
        print(f"No images found under {args.dataset}/real and {args.dataset}/ai")
        return 2

    settings = get_settings()
    classifier = OnnxMLClassifier(
        model_id=settings.ml_model_id,
        model_file=settings.ml_model_file,
        revision=settings.ml_model_revision,
        cache_dir=settings.ml_cache_dir,
        device=settings.ml_device,
        local_path=settings.ml_local_path,
    )
    print(f"Model: {classifier.model_id} ({classifier.model_version})")
    print(f"Images: {len(items)}  Threshold: {args.threshold}\n")

    rows = []
    tp = fp = tn = fn = skipped = 0
    for path, label in items:
        content_type = mimetypes.guess_type(path.name)[0] or "image/jpeg"
        prediction = classifier.predict(path.read_bytes(), content_type)
        if prediction is None:
            skipped += 1
            print(f"SKIP  {path} (no ML score)")
            continue
        probability = prediction.ai_probability
        predicted = 1 if probability >= args.threshold else 0
        correct = predicted == label
        if label == 1 and predicted == 1:
            tp += 1
        elif label == 0 and predicted == 1:
            fp += 1
        elif label == 0 and predicted == 0:
            tn += 1
        else:
            fn += 1
        rows.append({
            "path": str(path),
            "label": "ai" if label else "real",
            "ai_probability": f"{probability:.4f}",
            "predicted": "ai" if predicted else "real",
            "correct": correct,
        })
        print(f"{'OK  ' if correct else 'MISS'}  {probability:6.1%} AI  "
              f"true={'ai' if label else 'real':4s}  {path.name}")

    scored = tp + fp + tn + fn
    if scored:
        print(f"\nAccuracy: {(tp + tn) / scored:.1%}  ({tp + tn}/{scored})")
        print(f"Confusion: TP={tp} FP={fp} TN={tn} FN={fn}")
        if tn + fp:
            print(f"False-positive rate (real flagged as AI): {fp / (tn + fp):.1%}")
        if tp + fn:
            print(f"False-negative rate (AI missed):          {fn / (tp + fn):.1%}")
    if skipped:
        print(f"Skipped (no score): {skipped}")

    if args.csv and rows:
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
