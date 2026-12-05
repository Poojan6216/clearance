"""``python -m bench.real.datasets {list,refresh,check} [dataset ...]``.

``refresh`` loads each dataset from its pinned source and writes its manifest; ``check`` loads it
again and compares with the committed manifest, exiting 1 on any difference; ``list`` prints the
committed counts. Loaders that cannot run here say why and are skipped by ``check`` only when
``--skip-unavailable`` is given.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from bench.real.datasets import dojo, injecagent, priorauth, taubench
from bench.real.datasets.common import (
    CACHE_DIR,
    ROOT,
    DatasetError,
    DownloadError,
    Item,
    Manifest,
    compare,
    read_manifest,
    write_manifest,
)

Loader = Callable[[Path], list[Item]]
Builder = Callable[[list[Item]], Manifest]

DATASETS: dict[str, tuple[Loader, Builder, Path]] = {
    priorauth.NAME: (
        lambda _c: priorauth.load(),
        priorauth.build_manifest,
        priorauth.MANIFEST_PATH,
    ),
    dojo.NAME: (lambda _c: dojo.load(), dojo.build_manifest, dojo.MANIFEST_PATH),
    injecagent.NAME: (
        lambda c: injecagent.load(cache_dir=c),
        injecagent.build_manifest,
        injecagent.MANIFEST_PATH,
    ),
    taubench.NAME: (
        lambda c: taubench.load(cache_dir=c),
        taubench.build_manifest,
        taubench.MANIFEST_PATH,
    ),
}


def describe(manifest: Manifest) -> str:
    counts = ", ".join(f"{k} {v}" for k, v in manifest.counts.items())
    return f"{manifest.dataset}: {counts} [{manifest.licence}; {manifest.pin}]"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m bench.real.datasets", description=__doc__)
    parser.add_argument("command", choices=("list", "refresh", "check"))
    parser.add_argument("datasets", nargs="*", help=f"default: all of {', '.join(DATASETS)}")
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--skip-unavailable", action="store_true")
    args = parser.parse_args(argv)
    names = args.datasets or list(DATASETS)
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        parser.error(f"unknown dataset(s): {unknown}")
    failures = 0
    for name in names:
        loader, builder, path = DATASETS[name]
        if args.command == "list":
            try:
                print(describe(read_manifest(path)))
            except DatasetError as exc:
                print(f"{name}: {exc}")
                failures += 1
            continue
        try:
            items = loader(args.cache_dir)
        except (DatasetError, DownloadError) as exc:
            print(f"{name}: unavailable — {exc}")
            if not args.skip_unavailable:
                failures += 1
            continue
        fresh = builder(items)
        if args.command == "refresh":
            write_manifest(fresh, path)
            print(f"{name}: wrote {path.relative_to(ROOT)} — {describe(fresh)}")
            continue
        committed = read_manifest(path)
        problems = compare(items, committed)
        if committed.pin != fresh.pin:
            problems.append(f"pin differs: manifest {committed.pin}, loader {fresh.pin}")
        if problems:
            failures += 1
            print(f"{name}: MISMATCH — " + "; ".join(problems))
        else:
            short = committed.item_set_digest[:12]
            print(f"{name}: {len(items)} item(s) reconstructed, digest {short}… matches")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
