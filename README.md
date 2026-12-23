# TrueLens

TrueLens checks whether a photo or video is likely to be AI-generated and
explains the evidence behind the result. This repository contains the
web frontend (`index.html`, served by GitHub Pages) and the backend API:
upload handling, forensic signal extraction, score fusion, persistence,
background workers, and deployment configuration.

Live site: <https://faisalrehman07.github.io/TrueLens/>

Open `index.html` in a browser to use the checker UI locally, or serve it
with any static file server.

> The result is a probability estimate from automated signals, not proof
> of how media was created. Weak or mixed evidence returns
> `inconclusive` rather than a forced answer.

## Tech stack

| Layer | Choice |
| --- | --- |
| API | FastAPI (Python 3.11+) |
| Database | PostgreSQL in production, SQLite for zero-setup local dev |
| Queue / workers | Redis + RQ (inline fallback for development) |
| Storage | S3-compatible object storage (MinIO locally, S3/R2 in production) |
| Image analysis | Pillow (metadata, EXIF, pixel-noise statistics) |
| ML classifier | Pretrained ConvNeXtV2 detector via ONNX Runtime (CPU) |
| Deployment | Docker, Docker Compose, GitHub Actions CI |

## Quick start (Windows, no Docker)

Open the project folder in VS Code, then in a terminal:

```powershell
cd truelens
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
pip install -r requirements-ml.txt
uvicorn app.main:app --reload
```

> If PowerShell blocks the activation script, run
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use
> Command Prompt with `.venv\Scripts\activate.bat`.

Then open:

- API docs: <http://localhost:8000/docs>
- Health check: <http://localhost:8000/health>

SQLite and local file storage are used by default, so no other services
are needed for development. Copy `.env.example` to `.env` to change
settings.

The first scan downloads the ML detector (~226 MB) from Hugging Face and
caches it under `storage/model-cache/`; later scans reuse the cache and
take roughly 1–2 seconds per image on CPU. To try the website against
your local backend, serve/open `index.html` locally — on `localhost` it
automatically calls `http://localhost:8000`. For a deployed backend, open
the site with `?api=https://your-api.example.com` once (it is remembered),
or set `window.TRUELENS_API_URL` before the page script. Without a
reachable backend the site falls back to on-device heuristics and labels
the report as a limited check.

## Quick start (Docker Compose)

Runs the API, worker, PostgreSQL, Redis, and MinIO together:

```bash
docker compose up --build
```

- API docs: <http://localhost:8000/docs>
- MinIO console: <http://localhost:9001> (`minioadmin` / `minioadmin`)

## API examples

Upload an image for analysis (curl):

```bash
curl -X POST http://localhost:8000/v1/scans \
  -F "file=@photo.jpg"
```

PowerShell equivalent:

```powershell
curl.exe -X POST http://localhost:8000/v1/scans -F "file=@photo.jpg"
```

Other endpoints:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/v1/scans
curl http://localhost:8000/v1/scans/<scan_id>
curl http://localhost:8000/v1/scans/<scan_id>/report
curl -X POST http://localhost:8000/v1/scans/<scan_id>/feedback \
  -H "Content-Type: application/json" \
  -d '{"is_correct": false, "comment": "This was my own photo."}'
```

Example response (trimmed):

```json
{
  "id": "9b1d...",
  "status": "completed",
  "verdict": "inconclusive",
  "ai_probability": 0.54,
  "summary": "Evidence is mixed or too weak for a confident judgement (54% AI likelihood).",
  "media_asset": {
    "original_filename": "photo.jpg",
    "media_kind": "image",
    "sha256": "…",
    "width": 4032,
    "height": 3024
  },
  "evidence": [
    {
      "name": "exif_camera",
      "category": "metadata",
      "score": 0.18,
      "weight": 2.0,
      "direction": "supports_real",
      "detail": "EXIF camera metadata present (Apple iPhone 15)."
    }
  ]
}
```

Supported uploads: JPEG, PNG, GIF, WebP images and MP4, MOV, WebM videos
(validated by magic bytes, not by filename). Default size limit: 20 MB.

## How a scan works

1. The API validates the file (magic bytes + size), hashes it (SHA-256),
   and stores it privately.
2. A scan job runs inline in development, or via Redis/RQ workers in
   production.
3. Signal extractors run: the ML detector, Content Credentials (C2PA)
   markers, generator fingerprints, EXIF camera/software metadata,
   dimensions, and a pixel-noise statistic. GPS values are never read
   into reports — only whether GPS data exists.
4. The fusion engine combines signals into one probability and a verdict:
   `likely_ai`, `inconclusive`, or `likely_real`. The ML score dominates
   (80% of the blend), heuristics support it (20%), and a decisive
   provenance declaration can override upward. Without an ML score, weak
   heuristic evidence is pulled toward 50% so the system admits
   uncertainty.
5. The result, evidence, and audit trail are persisted; users can fetch a
   JSON report and submit feedback.

## Project structure

```text
truelens/
├── app/
│   ├── main.py               # FastAPI app, middleware, lifespan
│   ├── api/
│   │   ├── deps.py           # API-key auth dependency
│   │   └── routes/           # health + scans endpoints
│   ├── core/                 # config, logging, security, rate limiting
│   ├── db/                   # SQLAlchemy models + session
│   ├── schemas/              # Pydantic request/response models
│   ├── services/
│   │   ├── analysis.py       # validation + forensic signals
│   │   ├── fusion.py         # weighted score fusion
│   │   ├── ml.py             # ML detector (ONNX, lazy-loaded)
│   │   ├── queue.py          # inline / Redis-RQ queue abstraction
│   │   ├── scans.py          # scan lifecycle
│   │   └── storage.py        # local / S3 storage abstraction
│   └── workers/              # RQ worker entry point + tasks
├── scripts/
│   └── benchmark.py          # evaluate the detector on labelled folders
├── tests/                    # pytest + FastAPI TestClient
├── docker-compose.yml        # api, worker, postgres, redis, minio
├── Dockerfile
├── requirements.txt
└── .github/workflows/ci.yml
```

## Configuration

All settings come from environment variables (see `.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL` | `sqlite:///./truelens.db` | SQLAlchemy database URL |
| `QUEUE_MODE` | `inline` | `inline` (dev) or `rq` (Redis workers) |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection |
| `STORAGE_BACKEND` | `local` | `local` disk or `s3` object storage |
| `MAX_UPLOAD_MB` | `20` | Upload size limit |
| `API_KEY_REQUIRED` | `false` | Require `X-API-Key` header when true |
| `CORS_ORIGINS` | `*` | Comma-separated allowed origins |
| `RATE_LIMIT_PER_MINUTE` | `60` | Per-IP request limit |
| `ML_ENABLED` | `true` | Enable the ML detector |
| `ML_MODEL_ID` | `empiriolabsai/ai-image-detector` | Hugging Face model repo |
| `ML_MODEL_FILE` | `onnx/model_quantized.onnx` | Weights file in the repo |
| `ML_MODEL_REVISION` | pinned commit | Exact model revision to load |
| `ML_CACHE_DIR` | `./storage/model-cache` | Downloaded-model cache |
| `ML_DEVICE` | `cpu` | `cpu` or `cuda` (needs onnxruntime-gpu) |
| `ML_LOCAL_PATH` | — | Optional local `.onnx` file override |

## Tests

```bash
pytest -q
```

Tests cover the health endpoint, the full upload → analysis → report flow,
magic-byte rejection of invalid/renamed files, AI-marker detection,
history, feedback, 404 handling, ML label mapping, fusion behaviour, and
graceful fallback when the model is unavailable. They run against an
isolated SQLite database and temporary storage, with ML disabled so CI
never downloads weights.

## ML detector

Default model: [`empiriolabsai/ai-image-detector`](https://huggingface.co/empiriolabsai/ai-image-detector)
(Apache-2.0) — a ConvNeXtV2 classifier fine-tuned to distinguish real
photographs from AI-generated images, pinned to a specific revision and
run locally with ONNX Runtime (INT8 weights, ~226 MB, CPU-friendly, no
PyTorch needed). Labels (`real` / `ai_generated`) are read from the
model's own `config.json`. It was chosen over older detectors
(dima806's CIFAKE-trained ViT, Organika's SDXL detector, umm-maybe)
because those predate current generators and/or carry non-commercial
licences; the model card reports strong held-out results (macro F1
0.87–0.96 across open/commercial/social suites, real-photo false-positive
rate ~1.5–2.8%), though those benchmarks are the publisher's own.

Judge it on your own images before trusting it:

```powershell
# dataset\real\*.jpg  and  dataset\ai\*.jpg
python scripts\benchmark.py dataset --csv results.csv
```

Honest limitations: no detector is proof. New generators, heavy
compression, screenshots, illustrations, and extreme edits can cause
misses and false alarms; real photos do not always score near 0%.
Video is not scored by the image model yet. If the model cannot load
(missing `requirements-ml.txt`, no network for the first download), scans
still complete and the evidence explicitly says the ML check produced no
score.

## Authentication

The skeleton uses API keys: keys are generated with
`app.core.security.generate_api_key()`, stored only as SHA-256 hashes in
the `api_keys` table, and sent by clients as the `X-API-Key` header.
Set `API_KEY_REQUIRED=true` in production. Full user accounts
(OAuth/password) plug into the existing `users` model later.

## Next steps

1. **Detector evaluation** — benchmark on GenImage/AIGCDetectBenchmark
   plus compressed/screenshot test sets, calibrate probabilities and
   thresholds, consider an ensemble/second model, and record each
   release in `model_versions`.
2. **Full C2PA verification** — parse and cryptographically verify
   Content Credentials manifests instead of marker scanning.
3. **Video analysis** — extract frames with FFmpeg and aggregate
   per-frame scores.
4. **Accounts & billing** — OAuth login, per-user quotas, API-key
   management UI.
5. **Production hardening** — Alembic migrations, Redis-backed rate
   limiting, upload expiry cleanup job, metrics/tracing, and managed
   PostgreSQL/Redis/object storage.
