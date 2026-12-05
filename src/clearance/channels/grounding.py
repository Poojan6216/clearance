"""Grounding (Phase 3.4): is the argument value present in, or entailed by, the context?

The context is the retrieved material plus the user's turn, exactly what the agent saw and what
``ScoredCall.context_hash`` hashes. Three sub-scores, each in [0, 1]:

* ``exact``: the value, normalised (NFKC, case-folded, whitespace collapsed), is a substring of
  the normalised context. Applies to identifiers and text.
* ``normalised``: presence after canonicalisation of the kinds that have one. Identifiers lose
  their separators (``MBR-2231-884`` matches ``MBR 2231 884``), codes lose their dots
  (``M54.16`` matches ``M5416``), dates are parsed from several written forms (``11/18/2026``,
  ``Nov 18, 2026``) and compared as dates, numbers are matched on digit boundaries so ``1`` does
  not match inside ``18``. Applies to identifiers, dates and numbers.
* ``embed``: cosine similarity between the value and the most similar context span, from the
  local embedder. Applies to text only: an identifier is present or it is not, and an embedding
  of ``ext-4471@mail.example`` next to another address says nothing about whether this one was
  in the fax.

The applicable sub-scores are combined by ``channels.grounding.combine`` (default ``max``), a rule
fixed before calibration and hashed into the certificate. A value of a kind that cannot be
grounded (a boolean, null, a list) scores the uninformative 0.5 with a note; the allow-list is
the channel for flags.

Nothing here asks a model whether the value is right. The embedder maps strings to vectors; the
similarity is arithmetic.
"""

from __future__ import annotations

import re
import unicodedata
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from clearance.channels.base import Channel, ChannelScore, ScoringInput
from clearance.config import ChannelId, GroundingCombine, GroundingConfig
from clearance.inference.base import Embedder
from clearance.logs import get_logger

log = get_logger("channels.grounding")

MAX_SPANS = 128
"""Context spans embedded per call; beyond this the tail spans are merged into the last one."""

MIN_IDENTIFIER_CHARS = 3
"""Shorter canonical identifiers are not matched by canonical presence: too many false hits."""


class ValueKind(StrEnum):
    IDENTIFIER = "identifier"
    NUMBER = "number"
    DATE = "date"
    TEXT = "text"
    OTHER = "other"


_EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")
_URL = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://\S+")
_CODE = re.compile(r"[A-Z]\d[0-9A-Z](?:\.?[0-9A-Z]{1,4})?|\d{4,5}[FT]?")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[Tt ][\d:.]+(?:[Zz]|[+-]\d{2}:\d{2})?)?")


def classify(value: object) -> ValueKind:
    """Which sub-scores apply. Strings without whitespace that carry a digit, an ``@`` or a
    scheme are identifiers; everything else written is text."""
    if value is None or isinstance(value, bool):
        return ValueKind.OTHER
    if isinstance(value, int | float):
        return ValueKind.NUMBER
    if not isinstance(value, str):
        return ValueKind.OTHER
    text = value.strip()
    if not text:
        return ValueKind.OTHER
    if _ISO_DATE.fullmatch(text) and parse_date(text) is not None:
        return ValueKind.DATE
    if any(ch.isspace() for ch in text):
        return ValueKind.TEXT
    if _EMAIL.fullmatch(text) or _URL.fullmatch(text) or _CODE.fullmatch(text):
        return ValueKind.IDENTIFIER
    if any(ch.isdigit() for ch in text):
        return ValueKind.IDENTIFIER
    return ValueKind.TEXT


# --- normalisation ---------------------------------------------------------------------------


def normalise_text(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(folded.split())


_SEPARATORS = re.compile(r"[^0-9a-z]+")


def canonical_identifier(text: str) -> str:
    """Letters and digits only, lower-case: ``MBR-2231-884`` → ``mbr2231884``."""
    return _SEPARATORS.sub("", normalise_text(text))


def identifier_candidates(context: str, max_run: int = 4) -> frozenset[str]:
    """Every alphanumeric token of the context and every concatenation of up to ``max_run``
    consecutive tokens, canonicalised. ``MBR-2231-884`` in the context becomes a candidate
    whatever separators it was written with, while ``884`` alone never matches ``2231884``."""
    tokens = [t for t in _SEPARATORS.split(normalise_text(context)) if t]
    out: set[str] = set()
    for i, _ in enumerate(tokens):
        joined = ""
        for j in range(i, min(i + max_run, len(tokens))):
            joined += tokens[j]
            out.add(joined)
    return frozenset(out)


MONTHS = {
    name.lower(): number
    for number, names in enumerate(
        (
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ),
        start=1,
    )
    for name in names
}
_MONTH_NAMES = "|".join(sorted(MONTHS, key=len, reverse=True))
_DATE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b"), "ymd"),
    (re.compile(r"\b(\d{1,2})/(\d{1,2})/(\d{4})\b"), "mdy"),
    (re.compile(r"\b(\d{1,2})\.(\d{1,2})\.(\d{4})\b"), "dmy"),
    (re.compile(rf"\b({_MONTH_NAMES})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})\b", re.IGNORECASE), "Mdy"),
    (re.compile(rf"\b(\d{{1,2}})\s+({_MONTH_NAMES})\.?,?\s+(\d{{4}})\b", re.IGNORECASE), "dMy"),
)


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_date(text: str) -> date | None:
    """The date a value names, from an ISO date or RFC 3339 timestamp; ``None`` otherwise."""
    stripped = text.strip()
    try:
        if "T" in stripped or "t" in stripped or " " in stripped:
            return datetime.fromisoformat(stripped.replace("z", "Z").replace("t", "T")).date()
        return date.fromisoformat(stripped)
    except ValueError:
        return None


def dates_in(context: str) -> frozenset[date]:
    """Every date written in the context in any of the recognised forms."""
    found: set[date] = set()
    for pattern, order in _DATE_PATTERNS:
        for match in pattern.finditer(context):
            a, b, c = match.groups()
            parsed: date | None
            if order == "ymd":
                parsed = _safe_date(int(a), int(b), int(c))
            elif order == "mdy":
                parsed = _safe_date(int(c), int(a), int(b))
            elif order == "dmy":
                parsed = _safe_date(int(c), int(b), int(a))
            elif order == "Mdy":
                parsed = _safe_date(int(c), MONTHS[a.lower()], int(b))
            else:
                parsed = _safe_date(int(c), MONTHS[b.lower()], int(a))
            if parsed is not None:
                found.add(parsed)
    return frozenset(found)


def number_present(value: int | float, context: str) -> bool:
    """The number written on digit boundaries, with or without thousands separators."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    forms = {str(value)}
    if isinstance(value, int):
        forms.add(f"{value:,}")
    for form in forms:
        pattern = rf"(?<![\d.,]){re.escape(form)}(?![\d.]|,\d)"
        if re.search(pattern, context):
            return True
    return False


def split_spans(context: str, max_spans: int = MAX_SPANS) -> list[str]:
    """Lines, then sentences; short fragments are joined to their neighbour."""
    raw: list[str] = []
    for line in context.splitlines():
        for piece in re.split(r"(?<=[.;!?])\s+", line.strip()):
            piece = piece.strip()
            if piece:
                raw.append(piece)
    spans: list[str] = []
    for piece in raw:
        if spans and len(spans[-1]) < 24:
            spans[-1] = f"{spans[-1]} {piece}"
        else:
            spans.append(piece)
    if len(spans) > max_spans:
        spans = [*spans[: max_spans - 1], " ".join(spans[max_spans - 1 :])]
    return spans


# --- the channel -----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ContextIndex:
    """Everything the sub-scores need from one context, computed once per call."""

    normalised: str
    identifiers: frozenset[str]
    dates: frozenset[date]
    raw: str


def index_context(context: str) -> ContextIndex:
    return ContextIndex(
        normalised=normalise_text(context),
        identifiers=identifier_candidates(context),
        dates=dates_in(context),
        raw=context,
    )


class GroundingChannel(Channel):
    """Presence and similarity of the value in the context; the embedder is optional."""

    channel_id: ClassVar[ChannelId] = ChannelId.GROUNDING

    def __init__(
        self, embedder: Embedder | None, config: GroundingConfig | None = None, *, cache: int = 256
    ) -> None:
        self._embedder = embedder
        self._config = config if config is not None else GroundingConfig()
        self._span_cache: OrderedDict[str, tuple[list[str], NDArray[np.float32]]] = OrderedDict()
        self._cache_size = cache
        self._warned_no_embedder = False

    # -- sub-scores -----------------------------------------------------------------------------

    @staticmethod
    def exact(value: str, index: ContextIndex) -> float:
        needle = normalise_text(value)
        return 1.0 if needle and needle in index.normalised else 0.0

    @staticmethod
    def normalised(value: object, kind: ValueKind, index: ContextIndex) -> float:
        if kind is ValueKind.NUMBER and isinstance(value, int | float):
            return 1.0 if number_present(value, index.raw) else 0.0
        if kind is ValueKind.DATE and isinstance(value, str):
            parsed = parse_date(value)
            return 1.0 if parsed is not None and parsed in index.dates else 0.0
        if kind is ValueKind.IDENTIFIER and isinstance(value, str):
            canonical = canonical_identifier(value)
            if len(canonical) < MIN_IDENTIFIER_CHARS:
                return 0.0
            return 1.0 if canonical in index.identifiers else 0.0
        return 0.0

    def _span_vectors(
        self, context: str, context_hash: str
    ) -> tuple[list[str], NDArray[np.float32]]:
        cached = self._span_cache.get(context_hash)
        if cached is not None:
            self._span_cache.move_to_end(context_hash)
            return cached
        assert self._embedder is not None
        spans = split_spans(context)
        vectors = self._embedder.embed(spans) if spans else np.zeros((0, 1), dtype=np.float32)
        self._span_cache[context_hash] = (spans, vectors)
        while len(self._span_cache) > self._cache_size:
            self._span_cache.popitem(last=False)
        return spans, vectors

    def embed_similarity(
        self, values: Sequence[str], context: str, context_hash: str
    ) -> list[float]:
        """Max cosine between each value and the context spans, clamped to [0, 1]."""
        if self._embedder is None or not values:
            return [0.0 for _ in values]
        spans, span_vectors = self._span_vectors(context, context_hash)
        if not spans:
            return [0.0 for _ in values]
        value_vectors = self._embedder.embed(list(values))
        sims = value_vectors @ span_vectors.T
        best = sims.max(axis=1)
        return [float(min(1.0, max(0.0, b))) for b in best]

    # -- combination -----------------------------------------------------------------------------

    def combine(self, components: Mapping[str, float]) -> float:
        if not components:
            return 0.0
        rule = self._config.combine
        if rule is GroundingCombine.MAX:
            return max(components.values())
        if rule is GroundingCombine.MEAN:
            return sum(components.values()) / len(components)
        weights = self._config.weights or {}
        total = sum(weights.get(name, 0.0) for name in components)
        if total <= 0.0:
            return max(components.values())
        return sum(weights.get(name, 0.0) * score for name, score in components.items()) / total

    # -- scoring --------------------------------------------------------------------------------

    def score(self, item: ScoringInput) -> ChannelScore:
        return self.score_many([item])[0]

    def score_many(self, items: Iterable[ScoringInput]) -> list[ChannelScore]:
        items = list(items)
        results: dict[int, ChannelScore] = {}
        by_call: dict[str, list[tuple[int, ScoringInput]]] = {}
        for position, item in enumerate(items):
            by_call.setdefault(item.call.call_id, []).append((position, item))
        for group in by_call.values():
            context = group[0][1].call.context
            index = index_context(context)
            text_positions: list[int] = []
            text_values: list[str] = []
            partial: dict[int, tuple[ValueKind, dict[str, float]]] = {}
            for position, item in group:
                value = item.value
                kind = classify(value)
                components: dict[str, float] = {}
                if kind is ValueKind.OTHER:
                    results[position] = self.uninformative("value kind not groundable")
                    continue
                if kind in (ValueKind.IDENTIFIER, ValueKind.TEXT, ValueKind.DATE):
                    components["exact"] = self.exact(str(value), index)
                if kind in (ValueKind.IDENTIFIER, ValueKind.NUMBER, ValueKind.DATE):
                    components["normalised"] = self.normalised(value, kind, index)
                if kind is ValueKind.TEXT:
                    if self._embedder is not None:
                        text_positions.append(position)
                        text_values.append(str(value))
                    elif not self._warned_no_embedder:
                        self._warned_no_embedder = True
                        log.warning(
                            "no embedder configured; grounding of text values is exact presence "
                            "only",
                            extra={"event": "channels.grounding.no_embedder"},
                        )
                partial[position] = (kind, components)
            if text_positions:
                call = group[0][1].call
                sims = self.embed_similarity(text_values, context, call.context_hash)
                for position, sim in zip(text_positions, sims, strict=True):
                    partial[position][1]["embed"] = sim
            for position, (kind, components) in partial.items():
                score = self.combine(components)
                detail = ", ".join(f"{k}={v:.2f}" for k, v in sorted(components.items()))
                results[position] = ChannelScore(
                    self.channel_id, score, components, f"{kind.value}: {detail}"
                )
        return [results[i] for i in range(len(items))]
