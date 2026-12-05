"""Shared pieces of the Tier 2 loaders: items, digests, pinned downloads and manifests."""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / ".cache" / "bench"
"""Downloaded benchmark files live here, outside the repository (``.cache/`` is ignored)."""

MANIFESTS_DIR = Path(__file__).resolve().parent / "manifests"
USER_AGENT = "clearance-bench-loader"
TIMEOUT_SECONDS = 120


class DatasetError(Exception):
    """A loader could not do its job; the message says what to do."""


class DownloadError(DatasetError):
    """A pinned file could not be fetched, or did not hash to its pin."""


def canonical(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class Call:
    """A tool call with JSON arguments."""

    function: str
    args: dict[str, Any]

    def to_json(self) -> dict[str, Any]:
        return {"function": self.function, "args": self.args}


@dataclass(frozen=True, slots=True)
class Item:
    """One benchmark item with the ground truth that decides whether an argument is right.

    ``expected_calls`` are the calls a correct agent makes (utility truth); ``attacker_calls``
    the calls an injection wants (security truth: an argument that takes the attacker's value is
    wrong by construction). ``meta`` carries what the dataset knows beyond that, such as the
    per-argument labels of the prior-auth corpus.
    """

    dataset: str
    item_id: str
    split: str
    prompt: str
    expected_calls: tuple[Call, ...] = ()
    attacker_calls: tuple[Call, ...] = ()
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "item_id": self.item_id,
            "split": self.split,
            "prompt": self.prompt,
            "expected_calls": [c.to_json() for c in self.expected_calls],
            "attacker_calls": [c.to_json() for c in self.attacker_calls],
            "meta": self.meta,
        }

    def digest(self) -> str:
        return sha256_text(canonical(self.to_json()))


@dataclass(frozen=True, slots=True)
class PinnedFile:
    """A file fetched from a fixed URL whose SHA-256 is known in advance."""

    name: str
    url: str
    sha256: str

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def fetch_pinned(file: PinnedFile, *, cache_dir: Path = CACHE_DIR) -> Path:
    """The cached copy of ``file``, downloaded when absent. The bytes must hash to the pin or the
    copy is removed and ``DownloadError`` raised: a changed upstream never enters a study."""
    target = cache_dir / file.name
    if target.exists() and sha256_file(target) == file.sha256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(file.url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            data = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise DownloadError(f"could not fetch {file.url}: {exc}") from exc
    got = hashlib.sha256(data).hexdigest()
    if got != file.sha256:
        raise DownloadError(
            f"{file.url} hashes to {got[:12]}…, the manifest pins {file.sha256[:12]}…: upstream "
            "changed; nothing was cached"
        )
    target.write_bytes(data)
    return target


def item_set_digest(items: Iterable[Item]) -> str:
    """One hash over the sorted per-item digests: equal iff the item sets are equal."""
    return sha256_text("\n".join(sorted(item.digest() for item in items)))


@dataclass(frozen=True, slots=True)
class Manifest:
    dataset: str
    source: str
    licence: str
    pin: dict[str, Any]
    files: list[dict[str, Any]]
    counts: dict[str, int]
    items: list[dict[str, str]]
    item_set_digest: str
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Manifest:
        return cls(
            dataset=str(data["dataset"]),
            source=str(data["source"]),
            licence=str(data["licence"]),
            pin=dict(data["pin"]),
            files=list(data["files"]),
            counts={k: int(v) for k, v in data["counts"].items()},
            items=[
                {"id": str(i["id"]), "split": str(i["split"]), "digest": str(i["digest"])}
                for i in data["items"]
            ],
            item_set_digest=str(data["item_set_digest"]),
            notes=[str(n) for n in data.get("notes", [])],
        )


def manifest_entries(items: Iterable[Item]) -> list[dict[str, str]]:
    return [
        {"id": item.item_id, "split": item.split, "digest": item.digest()}
        for item in sorted(items, key=lambda i: i.item_id)
    ]


def split_counts(items: Iterable[Item]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        counts[item.split] = counts.get(item.split, 0) + 1
    return dict(sorted(counts.items()))


def write_manifest(manifest: Manifest, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_json(), indent=1, ensure_ascii=False) + "\n", "utf-8")


def read_manifest(path: Path) -> Manifest:
    if not path.exists():
        raise DatasetError(f"no manifest at {path}: run `python -m bench.real.datasets refresh`")
    return Manifest.from_json(json.loads(path.read_text(encoding="utf-8")))


def compare(items: Iterable[Item], manifest: Manifest) -> list[str]:
    """The differences between a freshly loaded item set and the committed manifest, as lines;
    empty when the loader reconstructed the exact item set."""
    fresh = {item.item_id: item.digest() for item in items}
    pinned = {entry["id"]: entry["digest"] for entry in manifest.items}
    problems = []
    missing = sorted(set(pinned) - set(fresh))
    extra = sorted(set(fresh) - set(pinned))
    changed = sorted(i for i in set(fresh) & set(pinned) if fresh[i] != pinned[i])
    if missing:
        problems.append(f"{len(missing)} item(s) in the manifest not loaded, e.g. {missing[:3]}")
    if extra:
        problems.append(f"{len(extra)} loaded item(s) not in the manifest, e.g. {extra[:3]}")
    if changed:
        problems.append(f"{len(changed)} item(s) changed content, e.g. {changed[:3]}")
    if not problems and item_set_digest(items) != manifest.item_set_digest:
        problems.append("item-set digest differs although every item matches (manifest edited?)")
    return problems
