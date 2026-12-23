"""API-key helpers. Keys are stored only as SHA-256 hashes."""

import hashlib
import secrets


def hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key() -> tuple[str, str, str]:
    """Return (raw_key, key_hash, prefix). Show raw_key to the user once."""
    raw_key = "tl_" + secrets.token_urlsafe(32)
    return raw_key, hash_api_key(raw_key), raw_key[:10]
