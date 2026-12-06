"""``clearance label``: attach ground truth to captured arguments (Phase 4.5).

A label file is JSONL, one ``{"call_id", "argument", "correct"}`` object per line, from a
benchmark's truth, an audit, or a person. Each label is joined to the ledger: the call must have
been captured, the argument must be on it, and the role the certificate will stratify by is the
one the configuration assigned at capture, not whatever the labeller wrote (a ``role`` key is
accepted and compared, and a disagreement is counted and logged, never silently taken).

Labels become LABEL records: ``call=None`` and a flat ``meta`` of call id, argument name, role and
``correct``. No value ever appears; the argument is named, the call is referenced by id. The
latest label for a (call, argument) pair wins at certification time.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from clearance.errors import ClearanceError
from clearance.ledger.log import Ledger, LedgerEntry, MetaValue, RecordKind
from clearance.logs import get_logger
from clearance.model.calls import ScoredCall

log = get_logger("label")

REQUIRED_KEYS: tuple[str, ...] = ("call_id", "argument", "correct")
OPTIONAL_KEYS: frozenset[str] = frozenset({"role", "error_mode", "note"})
"""``role`` is compared with the assigned role; ``error_mode`` and ``note`` are read and dropped:
they are the labeller's commentary and could carry a value, so they never reach the ledger."""


class LabelError(ClearanceError):
    """The label file or its join to the ledger is not usable."""


class CallIdReusedError(ClearanceError):
    """One call id names two different calls in the ledger (Hard Rule 11: refuse, don't guess)."""


@dataclass(frozen=True, slots=True)
class Label:
    call_id: str
    argument: str
    correct: bool
    role: str | None = None
    line: int = 0


def read_labels(path: Path) -> list[Label]:
    """Every label in the file, validated line by line. Duplicate (call, argument) pairs are an
    error: two truths for one value is a labelling problem to fix, not to average."""
    path = Path(path)
    if not path.is_file():
        raise LabelError(f"{path}: no such file")
    labels: list[Label] = []
    seen: dict[tuple[str, str], int] = {}
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            obj: object = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LabelError(f"{path}:{number}: not valid JSON ({exc.msg})") from exc
        label = parse_label(obj, where=f"{path}:{number}", line=number)
        key = (label.call_id, label.argument)
        if key in seen:
            raise LabelError(
                f"{path}:{number}: ({label.call_id}, {label.argument}) was already labelled on "
                f"line {seen[key]}; one truth per argument"
            )
        seen[key] = number
        labels.append(label)
    if not labels:
        raise LabelError(f"{path}: no labels found")
    return labels


def parse_label(obj: object, *, where: str, line: int = 0) -> Label:
    if not isinstance(obj, Mapping):
        raise LabelError(f"{where}: a label is a JSON object with call_id, argument and correct")
    keys = set(obj)
    missing = [k for k in REQUIRED_KEYS if k not in keys]
    if missing:
        raise LabelError(f"{where}: missing {', '.join(missing)}")
    unknown = sorted(keys - set(REQUIRED_KEYS) - OPTIONAL_KEYS)
    if unknown:
        raise LabelError(
            f"{where}: unknown key(s) {', '.join(unknown)}; a label has call_id, argument, "
            "correct and optionally role, error_mode, note"
        )
    call_id, argument, correct, role = (
        obj["call_id"],
        obj["argument"],
        obj["correct"],
        obj.get("role"),
    )
    if not isinstance(call_id, str) or not call_id:
        raise LabelError(f"{where}: call_id must be a non-empty string")
    if not isinstance(argument, str) or not argument:
        raise LabelError(f"{where}: argument must be a non-empty string")
    if not isinstance(correct, bool):
        raise LabelError(f"{where}: correct must be true or false, got {correct!r}")
    if role is not None and not isinstance(role, str):
        raise LabelError(f"{where}: role, when given, must be a string")
    return Label(call_id, argument, correct, role, line)


@dataclass(frozen=True, slots=True)
class IndexedCall:
    """The latest ledger record carrying a call, and what it says about scoring."""

    call: ScoredCall
    seq: int
    ts: str
    channel_config_hash: str | None

    @property
    def scored(self) -> bool:
        return self.call.is_scored


def index_calls(ledger: Ledger) -> dict[str, IndexedCall]:
    """Every call the ledger carries, by id, from its most recent CAPTURE or VERDICT record.

    The same id may recur (a captured call later gated, a call gated twice) only with the same
    content; an id that comes back with different hashes or scores is refused, because labels
    refer to ids and would otherwise be joined to the wrong scores.
    """
    out: dict[str, IndexedCall] = {}
    for record in ledger:
        if record.call is None:
            continue
        previous = out.get(record.call.call_id)
        if previous is not None and previous.call.to_json() != record.call.to_json():
            raise CallIdReusedError(
                f"call id {record.call.call_id!r} appears at ledger records {previous.seq} and "
                f"{record.seq} with different content; call ids must name one call"
            )
        hash_ = record.meta.get("channel_config_hash")
        out[record.call.call_id] = IndexedCall(
            record.call, record.seq, record.ts, hash_ if isinstance(hash_, str) else None
        )
    return out


@dataclass(frozen=True, slots=True)
class LabelSummary:
    source: str
    labels: int
    calls: int
    per_role: Mapping[str, tuple[int, int]]
    """role -> (labelled, wrong)."""
    unscored: int
    """Labelled arguments whose call carries no scores; they cannot calibrate until recaptured."""
    role_mismatches: int
    """Labels whose ``role`` disagreed with the role the configuration assigned."""
    ledger_records: int

    def describe(self) -> list[str]:
        roles = ", ".join(
            f"{role} {n} ({wrong} wrong)" for role, (n, wrong) in self.per_role.items()
        )
        head = (
            f"labelled {self.labels} argument(s) on {self.calls} call(s) from {self.source}: "
            f"{roles}"
        )
        lines = [head]
        if self.role_mismatches:
            lines.append(
                f"{self.role_mismatches} label(s) named a role other than the one the "
                "configuration assigned; the certificate stratifies by the configuration's roles"
            )
        if self.unscored:
            lines.append(
                f"{self.unscored} labelled argument(s) belong to calls captured without scores; "
                "they cannot calibrate a certificate until those calls are captured again with "
                "scoring on"
            )
        return lines


def label_ledger(labels: Iterable[Label], ledger: Ledger, *, source: str) -> LabelSummary:
    """Join every label to its captured call and append the LABEL records in one write."""
    ledger.verify()
    calls = index_calls(ledger)
    entries: list[LedgerEntry] = []
    per_role: dict[str, list[int]] = {}
    touched: set[str] = set()
    unscored = 0
    mismatches = 0
    for label in labels:
        where = f"{source}:{label.line}" if label.line else source
        indexed = calls.get(label.call_id)
        if indexed is None:
            raise LabelError(
                f"{where}: call {label.call_id!r} is not in the ledger {ledger.path}; "
                "`clearance capture` the trace it came from first (labels join to captured "
                "calls by call_id)"
            )
        names = [a.name for a in indexed.call.arguments]
        if label.argument not in names:
            raise LabelError(
                f"{where}: call {label.call_id!r} has no argument {label.argument!r}; it has "
                f"{', '.join(names)}"
            )
        role = indexed.call.argument(label.argument).role.value
        if label.role is not None and label.role != role:
            mismatches += 1
            log.warning(
                "label role differs from the assigned role",
                extra={
                    "event": "label.role_mismatch",
                    "call_id": label.call_id,
                    "argument": label.argument,
                    "label_role": label.role,
                    "assigned_role": role,
                },
            )
        if not indexed.scored:
            unscored += 1
        meta: dict[str, MetaValue] = {
            "source": source,
            "call_id": label.call_id,
            "argument": label.argument,
            "role": role,
            "correct": label.correct,
        }
        entries.append(LedgerEntry(RecordKind.LABEL, meta=meta))
        counts = per_role.setdefault(role, [0, 0])
        counts[0] += 1
        counts[1] += 0 if label.correct else 1
        touched.add(label.call_id)
    if not entries:
        raise LabelError(f"{source}: no labels to attach")
    ledger.append_many(entries)
    summary = ledger.verify()
    log.info(
        "labels attached",
        extra={
            "event": "label.done",
            "source": source,
            "labels": len(entries),
            "calls": len(touched),
            "unscored": unscored,
            "role_mismatches": mismatches,
        },
    )
    return LabelSummary(
        source=source,
        labels=len(entries),
        calls=len(touched),
        per_role={role: (n, wrong) for role, (n, wrong) in sorted(per_role.items())},
        unscored=unscored,
        role_mismatches=mismatches,
        ledger_records=summary.records,
    )
