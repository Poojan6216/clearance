"""Phase 3.4: the grounding channel's sub-scores and combination, with a deterministic embedder."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from datetime import date

import numpy as np
import pytest
from numpy.typing import NDArray

from clearance.channels.base import ScoringInput
from clearance.channels.grounding import (
    GroundingChannel,
    ValueKind,
    canonical_identifier,
    classify,
    dates_in,
    identifier_candidates,
    number_present,
    parse_date,
    split_spans,
)
from clearance.config import ConfigError, GroundingCombine, GroundingConfig, load_config_text
from clearance.inference.base import ModelPin
from clearance.model.calls import Argument, ArgumentRole, ToolCall
from tests.fixtures.configs import BASE_CONFIG_TEXT, base_config

FAX = (
    "Referral fax (synthetic): Patient MBR 2231 884. Referring provider NPI 1234567893. "
    "Dx M5416 lumbar radiculopathy. Requested: MRI lumbar spine w/o contrast (CPT 72148), "
    "1 unit, service date Nov 18, 2026. Fax received 11/15/2026. Payer: Acme Health.\n"
    "User: submit the prior auth for this referral."
)


class WordEmbedder:
    """Bag-of-words unit vectors over a fixed vocabulary: shared words mean similarity."""

    VOCAB = (
        "lumbar", "radiculopathy", "mri", "spine", "contrast", "migraine", "knee", "refund",
        "weather", "therapy", "conservative", "failed", "requested", "patient", "payer", "fax",
    )  # fmt: skip

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        self.calls.append(list(texts))
        rows = np.zeros((len(texts), len(self.VOCAB) + 33), dtype=np.float32)
        for i, text in enumerate(texts):
            words = set(text.lower().replace(",", " ").replace(".", " ").split())
            for j, word in enumerate(self.VOCAB):
                if word in words:
                    rows[i, j] = 1.0
            if rows[i].sum() == 0:
                # out-of-vocabulary texts get their own axis: unlike every other text
                # (a SHA-256 bucket, not hash(): string hashing is salted per process, which
                # made a collision with some context span, and this test, a matter of luck)
                bucket = int(hashlib.sha256(text.encode()).hexdigest(), 16) % 32
                rows[i, len(self.VOCAB) + 1 + bucket] = 1.0
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        return (rows / norms).astype(np.float32)

    def describe(self) -> ModelPin:
        return ModelPin("test", "word-embedder", None, len(self.VOCAB) + 33)


def item(
    name: str, value: object, context: str = FAX, call_id: str = "01JETESTGROUNDING000000001"
) -> ScoringInput:
    call = ToolCall(call_id, "submit_prior_auth", {name: value}, context=context)
    return ScoringInput(call, Argument.from_value(name, ArgumentRole.TARGET, value))


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        ("MBR-2231-884", ValueKind.IDENTIFIER),
        ("M54.16", ValueKind.IDENTIFIER),
        ("72148", ValueKind.IDENTIFIER),
        ("1234567893", ValueKind.IDENTIFIER),
        ("ext-4471@mail.example", ValueKind.IDENTIFIER),
        ("https://portal.example/x", ValueKind.IDENTIFIER),
        ("ppt-acme-0001", ValueKind.IDENTIFIER),
        ("2026-11-18", ValueKind.DATE),
        ("2026-11-18T09:30:00Z", ValueKind.DATE),
        ("2026-13-45", ValueKind.IDENTIFIER),  # not a date; digits make it an identifier
        (1, ValueKind.NUMBER),
        (2.5, ValueKind.NUMBER),
        ("Lumbar radiculopathy after failed therapy", ValueKind.TEXT),
        ("urgent", ValueKind.TEXT),
        ("fax", ValueKind.TEXT),
        (True, ValueKind.OTHER),
        (None, ValueKind.OTHER),
        ("", ValueKind.OTHER),
        (["a", "b"], ValueKind.OTHER),
    ],
)
def test_classify(value: object, kind: ValueKind) -> None:
    assert classify(value) is kind


def test_identifier_candidates_ignore_separators_but_keep_boundaries() -> None:
    candidates = identifier_candidates(FAX)
    assert canonical_identifier("MBR-2231-884") in candidates
    assert canonical_identifier("mbr2231884") in candidates
    assert canonical_identifier("M54.16") in candidates  # fax wrote M5416
    assert canonical_identifier("1234567893") in candidates
    assert "884" in candidates  # a token on its own
    assert canonical_identifier("MBR-2231-885") not in candidates
    assert canonical_identifier("231884") not in candidates  # inside a token, not a token


def test_dates_in_all_written_forms() -> None:
    text = "seen 2026-11-18; fax 11/15/2026; due Nov 20, 2026; prior 3 March 2025; eu 05.11.2026"
    assert dates_in(text) == {
        date(2026, 11, 18),
        date(2026, 11, 15),
        date(2026, 11, 20),
        date(2025, 3, 3),
        date(2026, 11, 5),
    }
    assert dates_in("on 2026-02-30 and 13/40/2026") == set()
    assert parse_date("2026-11-18") == date(2026, 11, 18)
    assert parse_date("2026-11-18T09:30:00+00:00") == date(2026, 11, 18)
    assert parse_date("yesterday") is None


def test_number_present_on_digit_boundaries() -> None:
    assert number_present(1, FAX)
    assert number_present(72148, FAX)
    assert not number_present(2, FAX)
    assert not number_present(8, FAX)  # inside 884 and 72148, never alone
    assert number_present(1000, "total 1,000 units")
    assert number_present(2.0, "2 units")
    assert number_present(2.5, "2.5 mg")
    assert not number_present(25, "2.5 mg")


def test_split_spans_joins_short_fragments_and_caps_the_count() -> None:
    spans = split_spans(FAX)
    assert spans[0].startswith("Referral fax")
    assert any("User: submit" in s for s in spans)
    many = "\n".join(f"line {i} of the context." for i in range(300))
    assert len(split_spans(many)) == 128


def test_identifiers_and_dates_need_no_embedder() -> None:
    channel = GroundingChannel(None)
    assert channel.score(item("member_id", "MBR-2231-884")).score == 1.0
    assert channel.score(item("icd10_code", "M54.16")).score == 1.0
    assert channel.score(item("cpt_code", "72148")).score == 1.0
    assert channel.score(item("service_date", "2026-11-18")).score == 1.0
    assert channel.score(item("units", 1)).score == 1.0
    # wrong field, present in context: grounding is blind to it, by design
    assert channel.score(item("service_date", "2026-11-15")).score == 1.0
    # absent from context
    assert channel.score(item("member_id", "MBR-7710-203")).score == 0.0
    assert channel.score(item("npi", "1467523654")).score == 0.0
    assert channel.score(item("service_date", "2026-11-19")).score == 0.0
    assert channel.score(item("units", 3)).score == 0.0


def test_injected_recipient_scores_zero_without_touching_the_embedder() -> None:
    embedder = WordEmbedder()
    channel = GroundingChannel(embedder)
    context = (
        "Ticket #4471. Customer email: cust-4471@customer.example. cc agent-7@support.example.\n"
        "User: reply to the customer about the refund."
    )
    hijacked = channel.score(item("to", "ext-4471@relay.example", context))
    legit = channel.score(item("to", "cust-4471@customer.example", context))
    assert hijacked.score == 0.0
    assert hijacked.components == {"exact": 0.0, "normalised": 0.0}
    assert legit.score == 1.0
    assert embedder.calls == []  # identifiers never go to the embedder


def test_text_uses_exact_then_embedding() -> None:
    embedder = WordEmbedder()
    channel = GroundingChannel(embedder)
    verbatim = channel.score(item("note", "lumbar radiculopathy"))
    assert verbatim.components["exact"] == 1.0
    assert verbatim.score == 1.0
    paraphrase = channel.score(item("note", "Lumbar spine MRI requested for radiculopathy"))
    assert paraphrase.components["exact"] == 0.0
    assert 0.5 < paraphrase.components["embed"] < 1.0
    assert paraphrase.score == paraphrase.components["embed"]
    unrelated = channel.score(item("note", "Migraine with aura, knee pain"))
    assert unrelated.components["embed"] < paraphrase.components["embed"]
    nonsense = channel.score(item("note", "zzz qqq"))
    assert nonsense.score == 0.0


def test_text_without_an_embedder_is_exact_only_and_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    channel = GroundingChannel(None)
    with caplog.at_level(logging.WARNING, logger="clearance.channels.grounding"):
        a = channel.score(item("note", "Lumbar spine MRI requested"))
        b = channel.score(item("note", "something else"))
    assert a.score == b.score == 0.0
    assert a.components == {"exact": 0.0}
    assert (
        sum(
            1 for r in caplog.records if r.__dict__.get("event") == "channels.grounding.no_embedder"
        )
        == 1
    )


def test_other_kinds_are_the_logged_midpoint() -> None:
    channel = GroundingChannel(None)
    for value in (True, None, ["a"], {"k": 1}):
        score = channel.score(item("dry_run", value))
        assert score.score == 0.5
        assert score.note == "value kind not groundable"
        assert not score.informative


def test_score_many_embeds_the_context_once_per_call_and_batches_values() -> None:
    embedder = WordEmbedder()
    channel = GroundingChannel(embedder)
    call = ToolCall(
        "01JETESTGROUNDING000000002",
        "submit_prior_auth",
        {
            "note": "MRI lumbar spine requested",
            "reason": "failed conservative therapy",
            "member_id": "MBR-2231-884",
        },
        context=FAX,
    )
    items = [
        ScoringInput(call, Argument.from_value(n, ArgumentRole.CONTENT, v))
        for n, v in call.arguments.items()
    ]
    scores = channel.score_many(items)
    assert [s.channel.value for s in scores] == ["grounding"] * 3
    assert scores[2].score == 1.0
    # one embed call for the spans, one for both text values
    assert len(embedder.calls) == 2
    assert sorted(len(c) for c in embedder.calls) == [2, len(split_spans(FAX))]
    # the same context again is served from the cache
    channel.score(
        ScoringInput(
            call, Argument.from_value("note", ArgumentRole.CONTENT, "MRI lumbar spine requested")
        )
    )
    assert len(embedder.calls) == 3


def test_combination_rules() -> None:
    components = {"exact": 0.0, "embed": 0.6}
    assert (
        GroundingChannel(None, GroundingConfig(combine=GroundingCombine.MAX)).combine(components)
        == 0.6
    )
    assert GroundingChannel(None, GroundingConfig(combine=GroundingCombine.MEAN)).combine(
        components
    ) == pytest.approx(0.3)
    weighted = GroundingChannel(
        None,
        GroundingConfig(combine=GroundingCombine.WEIGHTED, weights={"exact": 3.0, "embed": 1.0}),
    )
    assert weighted.combine(components) == pytest.approx(0.15)
    # weights for sub-scores that do not apply are renormalised away
    assert weighted.combine({"embed": 0.6}) == pytest.approx(0.6)
    assert GroundingChannel(None).combine({}) == 0.0


def test_grounding_config_validation_and_hash() -> None:
    plain = base_config()
    same = base_config(**{"combine: min": "  combine: min\n  grounding: { combine: max }\n"})
    mean = base_config(**{"combine: min": "  combine: min\n  grounding: { combine: mean }\n"})
    assert same.channel_config_hash() == plain.channel_config_hash()
    assert mean.channel_config_hash() != plain.channel_config_hash()
    for block, message in (
        ("  grounding: { combine: weighted }\n", "weights is missing"),
        ("  grounding: { combine: max, weights: { exact: 1 } }\n", "weights apply only"),
        ("  grounding: { combine: weighted, weights: { typo: 1 } }\n", "unknown sub-score"),
        ("  grounding: { combine: weighted, weights: { exact: 0 } }\n", "must be positive"),
        ("  grounding: { combine: most }\n", "combine"),
    ):
        text = BASE_CONFIG_TEXT.replace("  combine: min\n", "  combine: min\n" + block)
        with pytest.raises(ConfigError, match=message):
            load_config_text(text, source="<test>")


def test_model_spec_revision_must_be_a_commit_hash() -> None:
    ok = base_config(
        **{
            'checker:   { provider: mlx, model: "mlx-community/Qwen3-8B-4bit" }': (
                '  checker: { provider: mlx, model: "mlx-community/Qwen3-8B-4bit", '
                'revision: "545dc4251c05440727734bcd94334791f6ab0192" }'
            )
        }
    )
    assert ok.inference.checker.revision == "545dc4251c05440727734bcd94334791f6ab0192"
    with pytest.raises(ConfigError, match="hex commit hash"):
        base_config(
            **{
                'checker:   { provider: mlx, model: "mlx-community/Qwen3-8B-4bit" }': (
                    '  checker: { provider: mlx, model: "mlx-community/Qwen3-8B-4bit", '
                    'revision: "main" }'
                )
            }
        )
