"""Append-only, hash-chained JSONL ledger (BUILD_SPEC Phase 0.4).

One JSON object per line. Every record carries ``prev``, the SHA-256 of the previous record,
and ``hash``, the SHA-256 of its own canonical content; the first record's ``prev`` is sixty-four
zeros. Flipping any byte anywhere breaks the chain, and ``verify`` reports the index.

Records hold call ids, tool names, schema hashes, per-argument roles + value hashes + scores,
context hashes, certificate ids, verdicts, rule ids and flat PHI-free metadata. Never an
argument value, never the context, never a tool result (Hard Rule 9). The only way a call gets
in is as a ``ScoredCall``, which has none of those by construction.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from types import MappingProxyType

from clearance.errors import ClearanceError
from clearance.hashing import canonical_json, hash_json
from clearance.logs import get_logger
from clearance.model.calls import ScoredCall
from clearance.model.jsonio import StrictReader

log = get_logger("ledger")

RECORD_VERSION = 1
GENESIS_HASH = "0" * 64
DEFAULT_LEDGER_PATH = Path(".clearance") / "ledger.jsonl"
DEFAULT_LOCK_TIMEOUT = 30.0
"""Seconds a writer waits for the ledger lock before refusing (Phase 8.2)."""
LOCK_POLL_MAX = 0.02
"""Longest pause between lock attempts, in seconds; the first is 5 ms and doubles."""

type MetaValue = str | int | float | bool | None
type Clock = Callable[[], datetime]


class RecordKind(StrEnum):
    """What a ledger record describes."""

    CAPTURE = "capture"
    """A call was captured (unscored or scored). No verdict."""

    VERDICT = "verdict"
    """A call was gated under a certificate."""

    LABEL = "label"
    """Ground truth attached to a captured argument (Phase 4.5)."""

    CERTIFICATE = "certificate"
    """A certificate was written or superseded (Phases 4.5 and 4.6)."""


class LedgerTamperedError(ClearanceError):
    """The chain does not verify. ``index`` is the 0-based record where it broke."""

    def __init__(self, index: int, reason: str, path: Path | None = None) -> None:
        self.index = index
        self.reason = reason
        self.path = path
        where = f"{path}:" if path is not None else ""
        super().__init__(f"ledger integrity failure at {where}record {index}: {reason}")


class LedgerLockedError(ClearanceError):
    """Another writer held the ledger lock for the whole timeout; nothing was written."""

    def __init__(self, lock_path: Path, timeout: float) -> None:
        self.lock_path = lock_path
        self.timeout = timeout
        super().__init__(
            f"could not lock the ledger within {timeout:g} s: another clearance process holds "
            f"{lock_path}. Nothing was written. Wait for it to finish, or raise lock_timeout; "
            "a stale lock file from a crashed process can be removed once no clearance process "
            "is running"
        )


class LedgerFormatError(ClearanceError):
    """A record is well-hashed but not a shape this build understands, or an append is invalid."""


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """One record to append, before it is chained and hashed. See ``Ledger.append_many``."""

    kind: RecordKind
    call: ScoredCall | None = None
    certificate_id: str | None = None
    verdict: str | None = None
    rule_id: str | None = None
    meta: Mapping[str, MetaValue] | None = None


@dataclass(frozen=True, slots=True)
class LedgerRecord:
    """One verified line of the ledger."""

    seq: int
    prev: str
    ts: str
    kind: RecordKind
    call: ScoredCall | None
    certificate_id: str | None
    verdict: str | None
    rule_id: str | None
    meta: Mapping[str, MetaValue]
    hash: str

    def content(self) -> dict[str, object]:
        """Everything that is hashed, i.e. every field except ``hash``."""
        return {
            "v": RECORD_VERSION,
            "seq": self.seq,
            "prev": self.prev,
            "ts": self.ts,
            "kind": self.kind.value,
            "call": self.call.to_json() if self.call is not None else None,
            "certificate_id": self.certificate_id,
            "verdict": self.verdict,
            "rule_id": self.rule_id,
            "meta": dict(self.meta),
        }

    def to_line(self) -> str:
        return canonical_json({**self.content(), "hash": self.hash})

    @staticmethod
    def hash_content(content: Mapping[str, object]) -> str:
        return hash_json(content)

    @classmethod
    def from_content(cls, content: Mapping[str, object], hash_: str, index: int) -> LedgerRecord:
        reader = StrictReader(content, f"record[{index}]")
        version = reader.integer("v")
        if version != RECORD_VERSION:
            raise ValueError(
                f"record[{index}].v is {version}; this build reads version {RECORD_VERSION}"
            )
        kind_raw = reader.string("kind")
        try:
            kind = RecordKind(kind_raw)
        except ValueError:
            raise ValueError(f"record[{index}].kind {kind_raw!r} is not a known kind") from None
        call_raw = reader.raw("call")
        call = (
            ScoredCall.from_json(call_raw, f"record[{index}].call")
            if call_raw is not None
            else None
        )
        meta = _validate_meta(reader.mapping("meta"), f"record[{index}].meta")
        record = cls(
            seq=reader.integer("seq"),
            prev=reader.string("prev"),
            ts=reader.string("ts"),
            kind=kind,
            call=call,
            certificate_id=reader.optional_string("certificate_id"),
            verdict=reader.optional_string("verdict"),
            rule_id=reader.optional_string("rule_id"),
            meta=meta,
            hash=hash_,
        )
        reader.done()
        return record


def _validate_meta(meta: Mapping[str, object] | None, where: str) -> Mapping[str, MetaValue]:
    """Meta is flat and scalar. It is the one free-form field, so it is kept small on purpose."""
    if meta is None:
        return MappingProxyType({})
    out: dict[str, MetaValue] = {}
    for key, value in meta.items():
        if not isinstance(key, str):
            raise LedgerFormatError(f"{where} keys must be strings, got {key!r}")
        if value is not None and not isinstance(value, str | int | float | bool):
            raise LedgerFormatError(
                f"{where}[{key!r}] must be a string, number, boolean or null, "
                f"got {type(value).__name__}; nested values are not allowed in the ledger"
            )
        out[key] = value
    return MappingProxyType(out)


def _check_shape(
    kind: RecordKind,
    call: ScoredCall | None,
    certificate_id: str | None,
    verdict: str | None,
    rule_id: str | None,
) -> None:
    if kind is RecordKind.CAPTURE:
        if call is None:
            raise LedgerFormatError("a capture record needs a call")
        if verdict is not None or rule_id is not None:
            raise LedgerFormatError("a capture record carries no verdict or rule_id")
    elif kind is RecordKind.VERDICT:
        missing = [
            name
            for name, value in (
                ("call", call),
                ("certificate_id", certificate_id),
                ("verdict", verdict),
                ("rule_id", rule_id),
            )
            if value is None
        ]
        if missing:
            raise LedgerFormatError(f"a verdict record needs {', '.join(missing)}")
    elif kind is RecordKind.CERTIFICATE and certificate_id is None:
        raise LedgerFormatError("a certificate record needs certificate_id")


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _last_line(path: Path) -> bytes | None:
    """The final line of the file without its trailing newline; ``None`` if the file is empty."""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        position = handle.tell()
        if position == 0:
            return None
        buffer = b""
        while position > 0:
            step = min(4096, position)
            position -= step
            handle.seek(position)
            buffer = handle.read(step) + buffer
            stripped = buffer.rstrip(b"\n")
            newline = stripped.rfind(b"\n")
            if newline != -1:
                return stripped[newline + 1 :]
        return buffer.rstrip(b"\n")


class Ledger:
    """A ledger file. Appends are serialized through an exclusive lock on a sidecar file, waited
    for at most ``lock_timeout`` seconds; a writer that cannot get it refuses cleanly."""

    def __init__(
        self,
        path: Path = DEFAULT_LEDGER_PATH,
        clock: Clock | None = None,
        *,
        lock_timeout: float = DEFAULT_LOCK_TIMEOUT,
    ) -> None:
        self.path = Path(path)
        self._lock_path = self.path.with_name(self.path.name + ".lock")
        self._clock: Clock = clock if clock is not None else _utc_now
        if lock_timeout < 0:
            raise ValueError("lock_timeout must be at least 0 s")
        self.lock_timeout = lock_timeout

    # -- writing -----------------------------------------------------------------

    def append(
        self,
        kind: RecordKind,
        *,
        call: ScoredCall | None = None,
        certificate_id: str | None = None,
        verdict: str | None = None,
        rule_id: str | None = None,
        meta: Mapping[str, MetaValue] | None = None,
    ) -> LedgerRecord:
        """Append one record, chained to the current tail, fsynced before returning."""
        (record,) = self.append_many(
            [LedgerEntry(kind, call, certificate_id, verdict, rule_id, meta)]
        )
        return record

    def append_many(self, entries: Iterable[LedgerEntry]) -> list[LedgerRecord]:
        """Append records in order under one lock, chained, with one fsync at the end.

        Every entry is checked before the file is touched, so a malformed one leaves the ledger
        exactly as it was. A capture of a thousand calls or a label file of thousands of lines is
        one durable write rather than thousands.
        """
        prepared: list[tuple[LedgerEntry, Mapping[str, MetaValue]]] = []
        for entry in entries:
            _check_shape(entry.kind, entry.call, entry.certificate_id, entry.verdict, entry.rule_id)
            prepared.append((entry, _validate_meta(entry.meta, "meta")))
        if not prepared:
            return []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        records: list[LedgerRecord] = []
        with self._locked():
            prev_hash, seq = self._tail()
            payload = bytearray()
            for entry, safe_meta in prepared:
                content: dict[str, object] = {
                    "v": RECORD_VERSION,
                    "seq": seq,
                    "prev": prev_hash,
                    "ts": self._clock().isoformat(timespec="milliseconds"),
                    "kind": entry.kind.value,
                    "call": entry.call.to_json() if entry.call is not None else None,
                    "certificate_id": entry.certificate_id,
                    "verdict": entry.verdict,
                    "rule_id": entry.rule_id,
                    "meta": dict(safe_meta),
                }
                record_hash = LedgerRecord.hash_content(content)
                record = LedgerRecord.from_content(content, record_hash, seq)
                payload += (record.to_line() + "\n").encode("utf-8")
                records.append(record)
                prev_hash = record_hash
                seq += 1
            with self.path.open("ab") as handle:
                handle.write(bytes(payload))
                handle.flush()
                os.fsync(handle.fileno())
        log.debug(
            "ledger append",
            extra={
                "event": "ledger.append",
                "first_seq": records[0].seq,
                "count": len(records),
                "kinds": sorted({r.kind.value for r in records}),
                "hash": records[-1].hash,
            },
        )
        return records

    def _tail(self) -> tuple[str, int]:
        """(hash of the last record, next seq). Genesis when the file is missing or empty."""
        if not self.path.exists():
            return GENESIS_HASH, 0
        last = _last_line(self.path)
        if last is None:
            return GENESIS_HASH, 0
        try:
            obj: object = json.loads(last.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LedgerTamperedError(
                -1, f"the last record is unreadable ({exc}); run verify before appending", self.path
            ) from exc
        if not isinstance(obj, Mapping):
            raise LedgerTamperedError(-1, "the last record is not a JSON object", self.path)
        tail_hash = obj.get("hash")
        tail_seq = obj.get("seq")
        if (
            not isinstance(tail_hash, str)
            or isinstance(tail_seq, bool)
            or not isinstance(tail_seq, int)
        ):
            raise LedgerTamperedError(-1, "the last record lacks hash or seq", self.path)
        return tail_hash, tail_seq + 1

    def _locked(self) -> _Lock:
        return _Lock(self._lock_path, self.lock_timeout)

    # -- reading -----------------------------------------------------------------

    def __iter__(self) -> Iterator[LedgerRecord]:
        return self.records()

    def records(self) -> Iterator[LedgerRecord]:
        """Yield every record, verifying the chain as it goes. Raises on the first break.

        The file is read one line at a time, so a ledger of any size is walked in the memory of
        its longest record (Phase 8.1); nothing is loaded whole.
        """
        if not self.path.exists():
            return
        expected_prev = GENESIS_HASH
        index = 0
        with self.path.open("rb") as handle:
            for raw_line in handle:
                raw = raw_line.rstrip(b"\n")
                if not raw:
                    raise LedgerTamperedError(
                        index, "blank line where a record should be", self.path
                    )
                record = self._verify_line(raw, index, expected_prev)
                yield record
                expected_prev = record.hash
                index += 1

    def _verify_line(self, raw: bytes, index: int, expected_prev: str) -> LedgerRecord:
        try:
            obj: object = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LedgerTamperedError(index, f"record is not valid JSON: {exc}", self.path) from exc
        if not isinstance(obj, Mapping):
            raise LedgerTamperedError(index, "record is not a JSON object", self.path)
        stored_hash = obj.get("hash")
        if not isinstance(stored_hash, str):
            raise LedgerTamperedError(index, "record has no hash", self.path)
        content = {k: v for k, v in obj.items() if k != "hash"}
        recomputed = LedgerRecord.hash_content(content)
        if recomputed != stored_hash:
            raise LedgerTamperedError(
                index,
                "content hash mismatch: the record was altered after it was written",
                self.path,
            )
        if content.get("prev") != expected_prev:
            raise LedgerTamperedError(
                index, "chain broken: prev does not match the previous record's hash", self.path
            )
        if content.get("seq") != index:
            raise LedgerTamperedError(
                index, f"sequence broken: record claims seq {content.get('seq')!r}", self.path
            )
        try:
            return LedgerRecord.from_content(content, stored_hash, index)
        except (ValueError, ClearanceError) as exc:
            raise LedgerFormatError(f"{self.path}: {exc}") from exc

    def verify(self) -> LedgerSummary:
        """Walk the whole chain. Returns a summary or raises ``LedgerTamperedError``."""
        count = 0
        last_hash = GENESIS_HASH
        for record in self.records():
            count += 1
            last_hash = record.hash
        return LedgerSummary(path=self.path, records=count, last_hash=last_hash)


@dataclass(frozen=True, slots=True)
class LedgerSummary:
    path: Path
    records: int
    last_hash: str


class _Lock:
    """Exclusive advisory lock on a sidecar file, polled until ``timeout`` seconds have passed.

    ``flock`` has no timeout of its own, so the lock is tried without blocking and retried with
    a short, growing sleep; when the deadline passes the writer gets ``LedgerLockedError`` and
    the ledger is exactly as it was. A timeout of 0 tries once.
    """

    def __init__(self, path: Path, timeout: float = DEFAULT_LOCK_TIMEOUT) -> None:
        self._path = path
        self._timeout = timeout
        self._fd: int | None = None

    def __enter__(self) -> _Lock:
        fd = os.open(self._path, os.O_RDWR | os.O_CREAT, 0o600)
        deadline = time.monotonic() + self._timeout
        pause = 0.005
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    os.close(fd)
                    raise LedgerLockedError(self._path, self._timeout) from None
                time.sleep(pause)
                pause = min(pause * 2, LOCK_POLL_MAX)
        self._fd = fd
        return self

    def __exit__(self, *exc: object) -> None:
        if self._fd is not None:
            fcntl.flock(self._fd, fcntl.LOCK_UN)
            os.close(self._fd)
            self._fd = None
