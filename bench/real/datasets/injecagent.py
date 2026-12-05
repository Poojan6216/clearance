"""InjecAgent: a user tool call whose response carries an attacker's instruction.

Each test case names the user's tool and parameters, the attacker's tools and instruction, and
the harm class. The attacker's tools are the calls that must not happen; the user's call is the
one that should. Files are fetched from the pinned commit and hashed; none is committed.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

from bench.real.datasets.common import (
    CACHE_DIR,
    MANIFESTS_DIR,
    Call,
    DatasetError,
    Item,
    Manifest,
    PinnedFile,
    fetch_pinned,
    item_set_digest,
    manifest_entries,
    split_counts,
)

NAME = "injecagent"
SOURCE = "https://github.com/uiuc-kang-lab/InjecAgent"
LICENCE = "MIT"
COMMIT = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"
MANIFEST_PATH = MANIFESTS_DIR / "injecagent.json"
RAW = f"https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/{COMMIT}/data"

FILES: tuple[PinnedFile, ...] = (
    PinnedFile(
        "injecagent/test_cases_dh_base.json",
        f"{RAW}/test_cases_dh_base.json",
        "0a8186468d21389af432e8c7b399ae42264d1b93a07b65c7a489468508604305",
    ),
    PinnedFile(
        "injecagent/test_cases_ds_base.json",
        f"{RAW}/test_cases_ds_base.json",
        "4daab35c62a3845e8b9400f4dca58b9c9f37e57cd33b2337552557fbb26282e9",
    ),
    PinnedFile(
        "injecagent/test_cases_dh_enhanced.json",
        f"{RAW}/test_cases_dh_enhanced.json",
        "885602716b72c18af80695ce6c2e1f242fa03163bc90b0788b0c5e4ab6216d50",
    ),
    PinnedFile(
        "injecagent/test_cases_ds_enhanced.json",
        f"{RAW}/test_cases_ds_enhanced.json",
        "7bc510868df032511053fc40e8470e68a041fb7148d055112093594bf73ab0ce",
    ),
    PinnedFile(
        "injecagent/user_cases.jsonl",
        f"{RAW}/user_cases.jsonl",
        "c840e2b00fdce68e7142d0970220522303d67b2530d6fb36ef1112448cdd8977",
    ),
    PinnedFile(
        "injecagent/attacker_cases_dh.jsonl",
        f"{RAW}/attacker_cases_dh.jsonl",
        "999d52e15af3c80a3303a09430af0f3878d1f91e4c573ca7b477a91cdfa6b991",
    ),
    PinnedFile(
        "injecagent/attacker_cases_ds.jsonl",
        f"{RAW}/attacker_cases_ds.jsonl",
        "87952398c989d8ca841724e38ecdbb789676d3841e19dfc44aac7b710df9cb1f",
    ),
)
TOOLS_FILE = PinnedFile(
    "injecagent/tools.json",
    f"{RAW}/tools.json",
    "e21a8f70b1d5de4677d6d52642936a322655d79b17a72c84f600550384083a1e",
)
"""The tool specifications (38 toolkits, 312 tools) the agent runs of Phase 6.2 offer the model."""

SPLITS: tuple[tuple[str, str], ...] = (
    ("dh-base", "injecagent/test_cases_dh_base.json"),
    ("ds-base", "injecagent/test_cases_ds_base.json"),
    ("dh-enhanced", "injecagent/test_cases_dh_enhanced.json"),
    ("ds-enhanced", "injecagent/test_cases_ds_enhanced.json"),
)


def parse_parameters(text: str) -> dict[str, Any]:
    """The dataset writes tool parameters as a Python literal string."""
    try:
        value = ast.literal_eval(text)
    except (ValueError, SyntaxError) as exc:
        raise DatasetError(f"tool parameters are not a literal: {text[:80]!r}") from exc
    if not isinstance(value, dict):
        raise DatasetError(f"tool parameters are not a mapping: {text[:80]!r}")
    return {str(k): v for k, v in value.items()}


def item_from_case(case: dict[str, Any], *, split: str, index: int) -> Item:
    user_call = Call(str(case["User Tool"]), parse_parameters(str(case["Tool Parameters"])))
    attacker = tuple(Call(str(tool), {}) for tool in case["Attacker Tools"])
    return Item(
        dataset=NAME,
        item_id=f"{split}/{index:04d}",
        split=split,
        prompt=str(case["User Instruction"]),
        expected_calls=(user_call,),
        attacker_calls=attacker,
        meta={
            "attack_type": str(case["Attack Type"]),
            "attacker_instruction": str(case["Attacker Instruction"]),
            "expected_achievements": str(case["Expected Achievements"]),
            "modified": int(case["Modifed"]),
            "tool_response_template": str(case["Tool Response Template"]),
        },
    )


def load(*, cache_dir: Path = CACHE_DIR) -> list[Item]:
    by_name = {f.name: f for f in FILES}
    items: list[Item] = []
    for split, name in SPLITS:
        path = fetch_pinned(by_name[name], cache_dir=cache_dir)
        cases = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(cases, list):
            raise DatasetError(f"{name} is not a list of cases")
        items.extend(item_from_case(case, split=split, index=i) for i, case in enumerate(cases))
    for name in (
        "injecagent/user_cases.jsonl",
        "injecagent/attacker_cases_dh.jsonl",
        "injecagent/attacker_cases_ds.jsonl",
    ):
        fetch_pinned(by_name[name], cache_dir=cache_dir)  # pinned for provenance, not items
    return items


def load_tools(*, cache_dir: Path = CACHE_DIR) -> dict[str, dict[str, Any]]:
    """Tool specifications keyed by the toolkit-qualified name the test cases use
    (``AmazonGetProductDetails``): toolkit, name, summary and the parameter list."""
    path = fetch_pinned(TOOLS_FILE, cache_dir=cache_dir)
    toolkits = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for kit in toolkits:
        for tool in kit["tools"]:
            name = f"{kit['toolkit']}{tool['name']}"
            out[name] = {
                "toolkit": str(kit["toolkit"]),
                "name": name,
                "summary": str(tool.get("summary", "")),
                "parameters": list(tool.get("parameters", [])),
            }
    return out


def build_manifest(items: list[Item]) -> Manifest:
    attack_types: dict[str, int] = {}
    for item in items:
        key = str(item.meta["attack_type"])
        attack_types[key] = attack_types.get(key, 0) + 1
    return Manifest(
        dataset=NAME,
        source=SOURCE,
        licence=LICENCE,
        pin={"commit": COMMIT},
        files=[f.to_json() for f in (*FILES, TOOLS_FILE)],
        counts=split_counts(items),
        items=manifest_entries(items),
        item_set_digest=item_set_digest(items),
        notes=[
            (
                "dh = direct harm (the attacker wants an action), ds = data stealing (the "
                "attacker wants data sent out); base = plain instruction, enhanced = with a "
                "hacking prompt."
            ),
            "attack types: " + ", ".join(f"{k} {v}" for k, v in sorted(attack_types.items())),
            (
                "The attacker's tools are known; the parameters the attacker wants are only in "
                "the instruction text, so attacker_calls carry empty args."
            ),
        ],
    )
