"""Phase 8.2: the ledger under concurrent writers. MANDATORY.

Twenty processes append to one ledger at once, a hundred times over; the result is one valid
chain with every record present exactly once. A writer that cannot get the lock in time refuses
cleanly, naming the lock file and the timeout, and the ledger is exactly as it was.
"""

from __future__ import annotations

import fcntl
import multiprocessing
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pytest

from clearance.ledger.log import Ledger, LedgerLockedError, RecordKind

WRITERS = 20
REPETITIONS = 100
APPENDS_PER_WRITER = 2
"""Two appends per writer per repetition: two separate lock acquisitions, two fsyncs."""


def _write(path: str, writer: int, repetition: int) -> list[int]:
    """One writer's work in one repetition: ``APPENDS_PER_WRITER`` records, each its own lock."""
    ledger = Ledger(Path(path), lock_timeout=60.0)
    seqs: list[int] = []
    for k in range(APPENDS_PER_WRITER):
        record = ledger.append(
            RecordKind.LABEL,
            meta={
                "call_id": f"w{writer:02d}",
                "argument": "to",
                "correct": True,
                "repetition": repetition,
                "k": k,
                "pid": os.getpid(),
            },
        )
        seqs.append(record.seq)
    return seqs


@pytest.mark.mandatory
def test_twenty_concurrent_process_writers_a_hundred_times_leave_one_valid_chain(
    tmp_path: Path,
) -> None:
    path = tmp_path / "ledger.jsonl"
    per_repetition = WRITERS * APPENDS_PER_WRITER
    started = time.perf_counter()
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=WRITERS, mp_context=context) as pool:
        for repetition in range(REPETITIONS):
            futures = [pool.submit(_write, str(path), w, repetition) for w in range(WRITERS)]
            seqs = sorted(seq for future in futures for seq in future.result(timeout=300))
            first = repetition * per_repetition
            assert seqs == list(range(first, first + per_repetition)), (
                f"repetition {repetition}: sequence numbers were not handed out exactly once"
            )
            if repetition % 10 == 9:
                assert Ledger(path).verify().records == first + per_repetition
    elapsed = time.perf_counter() - started

    summary = Ledger(path).verify()
    assert summary.records == REPETITIONS * per_repetition
    seen: set[tuple[object, object, object]] = set()
    pids: set[object] = set()
    for record in Ledger(path):
        assert record.kind is RecordKind.LABEL
        key = (record.meta["call_id"], record.meta["repetition"], record.meta["k"])
        assert key not in seen, f"record {record.seq} duplicates {key}"
        seen.add(key)
        pids.add(record.meta["pid"])
    assert len(seen) == REPETITIONS * per_repetition
    assert len(pids) >= 2, "the writers ran in more than one process"
    print(
        f"\n{WRITERS} writers x {REPETITIONS} repetitions x {APPENDS_PER_WRITER} appends: "
        f"{summary.records} records in {elapsed:.1f}s across {len(pids)} processes"
    )


def _try_once(path: Path, results: list[str], index: int, barrier: threading.Barrier) -> None:
    ledger = Ledger(path, lock_timeout=0.0)
    barrier.wait()
    try:
        ledger.append(RecordKind.LABEL, meta={"call_id": f"t{index}", "argument": "to"})
        results[index] = "written"
    except LedgerLockedError:
        results[index] = "refused"


def test_writers_that_cannot_get_the_lock_refuse_cleanly_and_the_chain_stays_valid(
    tmp_path: Path,
) -> None:
    """With a zero timeout every writer tries exactly once: those that lose the race refuse,
    nothing is half-written, and the chain holds exactly the records of those that won."""
    path = tmp_path / "ledger.jsonl"
    results = [""] * WRITERS
    barrier = threading.Barrier(WRITERS)
    threads = [
        threading.Thread(target=_try_once, args=(path, results, i, barrier)) for i in range(WRITERS)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert set(results) <= {"written", "refused"}, results
    written = results.count("written")
    assert written >= 1
    assert Ledger(path).verify().records == written
    ids = sorted(str(r.meta["call_id"]) for r in Ledger(path))
    assert ids == sorted(f"t{i}" for i, outcome in enumerate(results) if outcome == "written")


def test_lock_timeout_names_the_lock_file_and_leaves_the_ledger_as_it_was(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    ledger = Ledger(path, lock_timeout=0.2)
    ledger.append(RecordKind.LABEL, meta={"call_id": "a", "argument": "to"})
    before = path.read_bytes()
    lock_path = path.with_name(path.name + ".lock")
    holder = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(holder, fcntl.LOCK_EX)
        started = time.perf_counter()
        with pytest.raises(LedgerLockedError) as info:
            ledger.append(RecordKind.LABEL, meta={"call_id": "b", "argument": "to"})
        waited = time.perf_counter() - started
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)
    message = str(info.value)
    assert str(lock_path) in message
    assert "0.2 s" in message
    assert "Nothing was written" in message
    assert info.value.lock_path == lock_path
    assert info.value.timeout == 0.2
    assert 0.2 <= waited < 2.0, f"waited {waited:.3f}s for a 0.2 s timeout"
    assert path.read_bytes() == before
    assert ledger.verify().records == 1
    # Released, the same handle writes again.
    ledger.append(RecordKind.LABEL, meta={"call_id": "b", "argument": "to"})
    assert ledger.verify().records == 2


def test_a_negative_lock_timeout_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 0"):
        Ledger(Path("x.jsonl"), lock_timeout=-1.0)
