"""Canonical hashing helpers shared by the ledger, certificates and value hashes.

Everything that is hashed goes through ``canonical_json`` first so that two logically equal
objects always produce the same digest regardless of key order or whitespace.
"""

from __future__ import annotations

import hashlib
import json


def canonical_json(obj: object) -> str:
    """Serialize ``obj`` as compact JSON with sorted keys. NaN and infinity are rejected."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def sha256_hex(data: bytes | str) -> str:
    """Hex SHA-256 of ``data``; strings are UTF-8 encoded first."""
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def hash_json(obj: object) -> str:
    """Hex SHA-256 of the canonical JSON form of ``obj``."""
    return sha256_hex(canonical_json(obj))
