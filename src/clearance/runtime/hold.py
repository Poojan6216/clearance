"""HOLD handling (Phase 4.4): what happens to a call the gate did not clear.

Three modes, chosen by ``hold.mode`` in ``clearance.yaml``:

``exit_code``
    For CI and scripts. Nothing beyond the process exit code: 1 HOLD, 2 UNCERTIFIABLE, 3 refused
    (BUILD_SPEC Phase 2.6). The handler counts and does nothing else.
``callback``
    For an in-process host (middleware, the MCP proxy, a framework adapter). The host passes a
    callable; it receives one ``HoldNotice`` per held call, synchronously, after the verdict is
    in the ledger. The CLI has no process to call back into, so this mode is refused there.
``queue_file``
    For a human tool. One JSON line per held call is appended to ``hold.queue_file``; the human
    tool reads the line, looks the call up **in their own system** by call id, and acts.

Every mode routes every verdict other than CLEAR: HOLD, UNCERTIFIABLE, and a refusal (rules 1-3).
Each of those means "the action does not proceed without a person", and the person needs to know
which of the three it was, so the notice carries the verdict and the rule id.

Hard Rule 9 applies to the queue file exactly as it applies to the ledger: the notice holds the
call id, the tool name, the verdict, the rule, the role-level reasons, and the ledger position.
It never holds an argument value, the context, or a tool result. Structurally it cannot: the
notice is built from ``GateOutcome`` and ``Evidence`` only, and both are derived from a
``ScoredCall``, which carries hashes and scores, never values. ``tests/test_hold.py`` seeds the
same twenty-plus secret formats as the ledger test through the queue and asserts none arrive.
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from clearance.config import HoldConfig, HoldMode
from clearance.errors import ClearanceError, LatticeError
from clearance.exit_codes import ExitCode
from clearance.ledger.log import LedgerRecord
from clearance.logs import get_logger
from clearance.model.verdict import Decision, Verdict

log = get_logger("runtime.hold")

NOTICE_VERSION = 1
"""Bump when a key is added to, removed from, or changes meaning in the queue-file line."""

NOTICE_KEYS: frozenset[str] = frozenset(
    {
        "v",
        "ts",
        "call_id",
        "tool",
        "verdict",
        "rule_id",
        "exit_code",
        "reasons",
        "roles",
        "certificate_id",
        "certificate_version",
        "source",
        "ledger_seq",
        "ledger_hash",
    }
)
"""The only keys a queue-file line may carry. Anything else is refused before it is written."""

HoldCallback = Callable[["HoldNotice"], None]


class HoldConfigError(ClearanceError):
    """The configured hold mode cannot be served by this caller (Hard Rule 11: fail loud)."""


@dataclass(frozen=True, slots=True)
class HoldNotice:
    """One call the gate did not clear, in the form a human tool reads. Value-free by design."""

    call_id: str
    tool_name: str
    verdict: str
    """``hold``, ``uncertifiable`` or ``refused``."""
    rule_id: str
    exit_code: ExitCode
    reasons: tuple[str, ...]
    """The lattice's reasons: role names, thresholds, scores, certificate statuses. No values."""
    roles: Mapping[str, str] = field(default_factory=dict)
    """Role name to its standing on this call: ``cleared``, ``below_threshold``,
    ``uncertifiable``, ``unknown``. Empty for a refusal, which has no evidence."""
    certificate_id: str | None = None
    certificate_version: int | None = None
    source: str | None = None
    """Where the call came from: the trace file name, ``<stdin>``, or the upstream name."""
    ledger_seq: int | None = None
    ledger_hash: str | None = None
    """The VERDICT record this notice refers to, so the two files can be joined."""

    def __post_init__(self) -> None:
        if self.verdict == Verdict.CLEAR.value:
            raise ClearanceError("a CLEAR verdict is not a hold; nothing to notify")
        object.__setattr__(self, "reasons", tuple(self.reasons))
        object.__setattr__(self, "roles", dict(sorted(self.roles.items())))

    def to_json(self, *, ts: str) -> dict[str, object]:
        payload: dict[str, object] = {
            "v": NOTICE_VERSION,
            "ts": ts,
            "call_id": self.call_id,
            "tool": self.tool_name,
            "verdict": self.verdict,
            "rule_id": self.rule_id,
            "exit_code": int(self.exit_code),
            "reasons": list(self.reasons),
            "roles": dict(self.roles),
            "certificate_id": self.certificate_id,
            "certificate_version": self.certificate_version,
            "source": self.source,
            "ledger_seq": self.ledger_seq,
            "ledger_hash": self.ledger_hash,
        }
        check_notice_payload(payload)
        return payload

    @classmethod
    def from_json(cls, obj: object, *, where: str = "<notice>") -> HoldNotice:
        if not isinstance(obj, Mapping):
            raise ClearanceError(f"{where}: a hold notice is a JSON object")
        check_notice_payload(obj, where=where)
        version = obj.get("v")
        if version != NOTICE_VERSION:
            raise ClearanceError(
                f"{where}: hold notice version {version!r}; this build reads {NOTICE_VERSION}"
            )
        reasons = obj.get("reasons", [])
        roles = obj.get("roles", {})
        if not isinstance(reasons, list) or not all(isinstance(r, str) for r in reasons):
            raise ClearanceError(f"{where}: reasons must be a list of strings")
        if not isinstance(roles, Mapping) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in roles.items()
        ):
            raise ClearanceError(f"{where}: roles must map role names to status words")
        return cls(
            call_id=_str(obj, "call_id", where),
            tool_name=_str(obj, "tool", where),
            verdict=_str(obj, "verdict", where),
            rule_id=_str(obj, "rule_id", where),
            exit_code=ExitCode(_int(obj, "exit_code", where)),
            reasons=tuple(reasons),
            roles=dict(roles),
            certificate_id=_opt_str(obj, "certificate_id", where),
            certificate_version=_opt_int(obj, "certificate_version", where),
            source=_opt_str(obj, "source", where),
            ledger_seq=_opt_int(obj, "ledger_seq", where),
            ledger_hash=_opt_str(obj, "ledger_hash", where),
        )


def _str(obj: Mapping[str, object], key: str, where: str) -> str:
    value = obj.get(key)
    if not isinstance(value, str) or not value:
        raise ClearanceError(f"{where}: {key} must be a non-empty string")
    return value


def _opt_str(obj: Mapping[str, object], key: str, where: str) -> str | None:
    value = obj.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ClearanceError(f"{where}: {key} must be a string or null")
    return value


def _int(obj: Mapping[str, object], key: str, where: str) -> int:
    value = obj.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ClearanceError(f"{where}: {key} must be an integer")
    return value


def _opt_int(obj: Mapping[str, object], key: str, where: str) -> int | None:
    value = obj.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ClearanceError(f"{where}: {key} must be an integer or null")
    return value


def check_notice_payload(payload: Mapping[str, object], *, where: str = "<notice>") -> None:
    """Refuse any line that is not exactly the documented shape (Hard Rule 9, Hard Rule 11).

    Keys must be the documented set; nested values are strings, integers, null, a list of
    strings (``reasons``) or a flat string-to-string map (``roles``). There is no key under
    which a value, a context or a tool result could travel, and an unknown key is refused.
    """
    unknown = sorted(set(payload) - NOTICE_KEYS)
    if unknown:
        raise ClearanceError(
            f"{where}: hold notice carries key(s) outside the documented shape: "
            f"{', '.join(unknown)}. The queue file holds the call id and the reason only"
        )
    for key, value in payload.items():
        if key == "reasons":
            if not isinstance(value, list) or not all(isinstance(r, str) for r in value):
                raise ClearanceError(f"{where}: reasons must be a list of strings")
        elif key == "roles":
            if not isinstance(value, Mapping) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in value.items()
            ):
                raise ClearanceError(f"{where}: roles must be a flat map of strings")
        elif value is not None and not isinstance(value, str | int):
            raise ClearanceError(f"{where}: {key} must be a string, an integer or null")


def role_standing(decision: Decision) -> dict[str, str]:
    """Each role on the call and where it stands, from the evidence alone."""
    out: dict[str, str] = {}
    for role, ev in decision.evidence.per_role.items():
        if not ev.present:
            continue
        if not ev.known:
            word = "unknown"
        elif ev.uncertifiable:
            word = "uncertifiable"
        elif ev.cleared:
            word = "cleared"
        elif ev.below_threshold:
            word = "below_threshold"
        else:  # pragma: no cover - a known, certified role is cleared or below the threshold
            word = ev.status.value if ev.status is not None else "unknown"
        out[role.value] = word
    return out


def notice_for(
    result: Decision | LatticeError,
    *,
    call_id: str,
    tool_name: str,
    exit_code: ExitCode,
    source: str | None,
    record: LedgerRecord | None,
) -> HoldNotice | None:
    """The notice for one gated call, or ``None`` when the call was CLEAR."""
    if isinstance(result, Decision):
        if result.verdict is Verdict.CLEAR:
            return None
        return HoldNotice(
            call_id=call_id,
            tool_name=tool_name,
            verdict=result.verdict.value,
            rule_id=result.rule_id,
            exit_code=exit_code,
            reasons=result.evidence.reasons,
            roles=role_standing(result),
            certificate_id=result.evidence.certificate_id,
            certificate_version=result.evidence.certificate_version,
            source=source,
            ledger_seq=record.seq if record is not None else None,
            ledger_hash=record.hash if record is not None else None,
        )
    return HoldNotice(
        call_id=call_id,
        tool_name=tool_name,
        verdict="refused",
        rule_id=result.rule_id,
        exit_code=exit_code,
        reasons=(str(result),),
        roles={},
        certificate_id=record.certificate_id if record is not None else None,
        certificate_version=None,
        source=source,
        ledger_seq=record.seq if record is not None else None,
        ledger_hash=record.hash if record is not None else None,
    )


class HoldHandler(Protocol):
    """Receives every held call. ``mode`` names the configured ``HoldMode``."""

    @property
    def mode(self) -> HoldMode: ...

    @property
    def held(self) -> int:
        """How many notices this handler has taken."""
        ...

    def handle(self, notice: HoldNotice) -> None: ...

    def describe(self) -> str:
        """One clause for the run summary, e.g. ``2 hold(s) appended to .clearance/holds.jsonl``."""
        ...


class ExitCodeHolds:
    """``exit_code``: the process exit code is the whole signal. Counts, nothing more."""

    mode = HoldMode.EXIT_CODE

    def __init__(self) -> None:
        self._held = 0

    @property
    def held(self) -> int:
        return self._held

    def handle(self, notice: HoldNotice) -> None:
        self._held += 1
        log.info(
            "held",
            extra={
                "event": "hold.exit_code",
                "call_id": notice.call_id,
                "verdict": notice.verdict,
                "rule_id": notice.rule_id,
                "exit_code": int(notice.exit_code),
            },
        )

    def describe(self) -> str:
        return f"{self._held} held; reported through the exit code"


class CallbackHolds:
    """``callback``: the host's callable is invoked once per held call, in order, synchronously.

    An exception from the callback propagates: the verdict is already in the ledger, and a host
    that cannot take a hold must find out now, not read about it later.
    """

    mode = HoldMode.CALLBACK

    def __init__(self, callback: HoldCallback) -> None:
        self._callback = callback
        self._held = 0

    @property
    def held(self) -> int:
        return self._held

    def handle(self, notice: HoldNotice) -> None:
        self._held += 1
        log.info(
            "held",
            extra={
                "event": "hold.callback",
                "call_id": notice.call_id,
                "verdict": notice.verdict,
                "rule_id": notice.rule_id,
            },
        )
        self._callback(notice)

    def describe(self) -> str:
        return f"{self._held} held; delivered to the callback"


class QueueFileHolds:
    """``queue_file``: one JSON line per held call, appended under an exclusive lock and fsynced.

    The file is append-only JSONL. A human tool tails it, joins ``ledger_seq`` to the ledger if it
    wants the full verdict evidence, and looks the call up by ``call_id`` in the system that holds
    the actual arguments. Nothing in this file lets anyone reconstruct them.
    """

    mode = HoldMode.QUEUE_FILE

    def __init__(self, path: Path, *, clock: Callable[[], datetime] | None = None) -> None:
        self.path = Path(path)
        self._clock = clock or (lambda: datetime.now(UTC))
        self._held = 0

    @property
    def held(self) -> int:
        return self._held

    def handle(self, notice: HoldNotice) -> None:
        ts = self._clock().isoformat(timespec="milliseconds")
        line = json.dumps(
            notice.to_json(ts=ts), ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            try:
                os.write(fd, (line + "\n").encode("utf-8"))
                os.fsync(fd)
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)
        self._held += 1
        log.info(
            "held",
            extra={
                "event": "hold.queue_file",
                "call_id": notice.call_id,
                "verdict": notice.verdict,
                "rule_id": notice.rule_id,
                "queue_file": str(self.path),
            },
        )

    def describe(self) -> str:
        return f"{self._held} held; appended to {self.path}"


def read_queue(path: Path) -> list[HoldNotice]:
    """Every notice in a queue file, in order. A malformed line names its number and is an error."""
    path = Path(path)
    if not path.is_file():
        raise ClearanceError(f"{path}: no such queue file")
    notices: list[HoldNotice] = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            obj: object = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ClearanceError(f"{path}:{number}: not valid JSON ({exc.msg})") from exc
        notices.append(HoldNotice.from_json(obj, where=f"{path}:{number}"))
    return notices


def handler_for(
    config: HoldConfig,
    *,
    on_hold: HoldCallback | None = None,
    clock: Callable[[], datetime] | None = None,
    caller: str = "this caller",
) -> HoldHandler:
    """The handler ``hold.mode`` asks for; refuses loudly when the caller cannot serve it.

    ``callback`` needs ``on_hold``; ``queue_file`` needs ``hold.queue_file`` (the config model
    already insists). A caller that gives ``on_hold`` under any other mode has misread its own
    configuration, and that is refused too rather than silently dropping the callable.
    """
    if config.mode is HoldMode.CALLBACK:
        if on_hold is None:
            raise HoldConfigError(
                f"hold.mode is 'callback' but {caller} has no callback to deliver holds to. "
                "Pass on_hold= from in-process code (middleware, the MCP proxy, a framework "
                "adapter), or set hold.mode to exit_code or queue_file"
            )
        return CallbackHolds(on_hold)
    if on_hold is not None:
        raise HoldConfigError(
            f"hold.mode is '{config.mode.value}' but a callback was given; holds would go to "
            f"{'the exit code' if config.mode is HoldMode.EXIT_CODE else 'the queue file'} and "
            "the callback would never fire. Set hold.mode: callback or drop the callback"
        )
    if config.mode is HoldMode.QUEUE_FILE:
        if config.queue_file is None:  # pragma: no cover - the config model refuses this first
            raise HoldConfigError("hold.mode is 'queue_file' but hold.queue_file is not set")
        return QueueFileHolds(config.queue_file, clock=clock)
    return ExitCodeHolds()
