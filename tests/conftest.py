"""Test setup: isolated SQLite DB + temp storage, inline queue.

Environment variables must be set before the app modules are imported,
because settings/engine are created at import time.
"""

import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="truelens-tests-")
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_tmp}/test.db")
os.environ.setdefault("STORAGE_LOCAL_DIR", f"{_tmp}/uploads")
os.environ.setdefault("STORAGE_BACKEND", "local")
os.environ.setdefault("QUEUE_MODE", "inline")
os.environ.setdefault("API_KEY_REQUIRED", "false")
os.environ.setdefault("RATE_LIMIT_PER_MINUTE", "1000")
# Deterministic tests: no model download in the API test suite.
os.environ.setdefault("ML_ENABLED", "false")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.db.session import init_db  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="session")
def client():
    init_db()
    with TestClient(app) as test_client:
        yield test_client
