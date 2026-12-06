"""Hard Rule 9 for the bench's own outputs: no argument value of a run reaches a file that must
hold none (the regenerated ledger, the scored run).

The check is string-wise on purpose: every string the output holds, and every key, is searched
for every value, so a value that happens to equal a word the output must contain (a role name, a
tool name) is reported rather than reasoned away. Two things are not searched as text, because
neither can carry a value:

* JSON numbers. A scored run is mostly cosine and token-F1 scores of up to sixteen digits, and a
  seven-digit member id can turn up inside one of them by chance.
* A field holding exactly a SHA-256 digest (``hash``, ``prev``, ``*_hash``: 64 lowercase hex
  characters) or a record timestamp (``ts``, ISO 8601). A digest is one-way and the timestamp is
  the ledger's own clock; a service date equal to the day the ledger was written is not a leak.
  These are compared whole against the values of the same shape, so a digest-shaped or
  timestamp-shaped value written raw into one is still caught, and a field of the right name but
  the wrong shape is searched as text like any other string.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

#: Shorter strings ("USD", "yes", a two-digit code) occur as words in any output, so they are
#: not checked; every string value at least this long is.
MIN_VALUE_LENGTH = 6

DIGEST = re.compile(r"[0-9a-f]{64}")
TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})")
DIGEST_KEYS = frozenset({"hash", "prev"})
TIMESTAMP_KEYS = frozenset({"ts"})
_JOIN = "\x00"


def checked_values(arguments: Mapping[str, object]) -> list[str]:
    """The argument values the check looks for: every string at least ``MIN_VALUE_LENGTH`` long."""
    return [v for v in arguments.values() if isinstance(v, str) and len(v) >= MIN_VALUE_LENGTH]


def _typed(key: str | None, value: str) -> bool:
    if key is None:
        return False
    if (key in DIGEST_KEYS or key.endswith("_hash")) and DIGEST.fullmatch(value):
        return True
    return key in TIMESTAMP_KEYS and TIMESTAMP.fullmatch(value) is not None


def _strings(node: object, key: str | None, text: list[str], typed: set[str]) -> None:
    if isinstance(node, str):
        if _typed(key, node):
            typed.add(node)
        else:
            text.append(node)
    elif isinstance(node, Mapping):
        for k, v in node.items():
            text.append(str(k))
            _strings(v, str(k), text, typed)
    elif isinstance(node, list | tuple):
        for item in node:
            _strings(item, key, text, typed)


def count_leaks(values: Iterable[str], rows: Iterable[object]) -> int:
    """How many of ``values`` occur in ``rows`` (parsed JSON): in any string or key as a
    substring, or equal to a digest or timestamp field of the same shape."""
    text: list[str] = []
    typed: set[str] = set()
    for row in rows:
        _strings(row, None, text, typed)
    haystack = _JOIN.join(text)
    return sum(1 for value in values if value in haystack or value in typed)


def jsonl_rows(path: Path) -> Iterator[object]:
    """Every row of a JSON Lines file, parsed."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)
