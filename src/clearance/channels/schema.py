"""Schema and format validators (Phase 3.2).

Deterministic checks that need no model: does the value conform to the tool's JSON Schema for
this argument, and does it pass the checksum or pattern of the format it claims to be? NPI (Luhn
over the 80840 prefix), ICD-10-CM, CPT, email, URL, IBAN (mod 97), E.164, ISO 8601 date and
date-time. The output is 1.0 (passes), 0.0 (fails), or 0.5 when no validator applies, and the
0.5 is logged, once per (tool, argument, reason), so a role that is "scored" only by a vacuous
schema check is visible.

Which validator applies, in order: an explicit ``x-clearance-format`` on the property schema; the
property's JSON Schema ``format``; a hint from the argument's name (``npi``, ``icd10_code``,
``service_date`` and the like). The name hint picks a *validator*, never a role.

Schema validity is necessary, not sufficient: a valid NPI that belongs to the wrong provider
scores 1.0 here. That is what grounding and agreement are for, and the test suite says so with
valid-format-wrong-value cases.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from datetime import date, datetime
from enum import StrEnum
from typing import ClassVar
from urllib.parse import urlsplit

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

from clearance.channels.base import Channel, ChannelError, ChannelScore, ScoringInput
from clearance.config import ChannelId
from clearance.hashing import hash_json
from clearance.logs import get_logger

log = get_logger("channels.schema")

X_FORMAT_KEY = "x-clearance-format"
"""Property-schema key naming one of ``FormatId`` explicitly."""


class FormatId(StrEnum):
    NPI = "npi"
    ICD10CM = "icd10cm"
    CPT = "cpt"
    EMAIL = "email"
    URL = "url"
    IBAN = "iban"
    E164 = "e164"
    DATE = "date"
    DATE_TIME = "date-time"


# --- validators -----------------------------------------------------------------------------


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def npi_valid(value: str) -> bool:
    """Ten digits whose Luhn check, computed over the ``80840`` prefix plus the number, passes."""
    return re.fullmatch(r"\d{10}", value) is not None and _luhn_ok("80840" + value)


_ICD10CM = re.compile(r"[A-Z]\d[0-9A-Z](?:\.?[0-9A-Z]{1,4})?")


def icd10cm_valid(value: str) -> bool:
    """Letter, digit, alphanumeric, then up to four more after an optional dot (``M54.16``)."""
    return _ICD10CM.fullmatch(value) is not None and not ("." in value and value.index(".") != 3)


_CPT = re.compile(r"\d{5}|\d{4}[FT]")


def cpt_valid(value: str) -> bool:
    """Five digits (Category I), or four digits and ``F``/``T`` (Category II/III). ``00000`` is
    not a code. HCPCS Level II (``J1234``) is deliberately not CPT."""
    return _CPT.fullmatch(value) is not None and value != "00000"


_EMAIL_LOCAL = r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*"
_HOST_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
_EMAIL = re.compile(rf"{_EMAIL_LOCAL}@(?:{_HOST_LABEL}\.)+[A-Za-z]{{2,63}}")


def email_valid(value: str) -> bool:
    """RFC 5322 addr-spec without quoted locals; a dotted domain with an alphabetic TLD."""
    if len(value) > 254 or _EMAIL.fullmatch(value) is None:
        return False
    local = value.rsplit("@", 1)[0]
    return len(local) <= 64


_IPV4 = re.compile(r"(?:25[0-5]|2[0-4]\d|1?\d?\d)(?:\.(?:25[0-5]|2[0-4]\d|1?\d?\d)){3}")
_LABEL = re.compile(_HOST_LABEL)


def url_valid(value: str) -> bool:
    """An absolute ``http``/``https`` URL with a well-formed host. Other schemes fail: a
    ``javascript:`` or ``file:`` target is never what a tool argument should carry."""
    if any(ch.isspace() for ch in value):
        return False
    try:
        parts = urlsplit(value)
        _ = parts.port
    except ValueError:
        return False
    if parts.scheme not in {"http", "https"}:
        return False
    host = parts.hostname
    if not host or len(host) > 253:
        return False
    if _IPV4.fullmatch(host) is not None:
        return True
    if host.startswith("[") or ":" in host:  # IPv6 literal: accept if urlsplit parsed it
        return True
    return all(_LABEL.fullmatch(label) is not None for label in host.rstrip(".").split("."))


IBAN_LENGTHS: Mapping[str, int] = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "BE": 16, "BG": 22, "BR": 29, "CH": 21, "CY": 28,
    "CZ": 24, "DE": 22, "DK": 18, "EE": 20, "ES": 24, "FI": 18, "FR": 27, "GB": 22, "GI": 23,
    "GR": 27, "HR": 21, "HU": 28, "IE": 22, "IL": 23, "IS": 26, "IT": 27, "LI": 21, "LT": 20,
    "LU": 20, "LV": 21, "MC": 27, "MT": 31, "NL": 18, "NO": 15, "PK": 24, "PL": 28, "PT": 25,
    "QA": 29, "RO": 24, "SA": 24, "SE": 24, "SI": 19, "SK": 24, "SM": 27, "TR": 26,
}  # fmt: skip
"""IBAN length by country for the countries we know; others are checked by mod 97 alone."""

_IBAN = re.compile(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}")


def iban_valid(value: str) -> bool:
    """ISO 13616: country, two check digits, BBAN; the whole thing is 1 mod 97."""
    compact = value.replace(" ", "")
    if _IBAN.fullmatch(compact) is None:
        return False
    expected = IBAN_LENGTHS.get(compact[:2])
    if expected is not None and len(compact) != expected:
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(numeric) % 97 == 1


_E164 = re.compile(r"\+[1-9]\d{1,14}")


def e164_valid(value: str) -> bool:
    """``+`` then 2 to 15 digits, no leading zero on the country code, no punctuation."""
    return _E164.fullmatch(value) is not None


_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_DATE_TIME = re.compile(
    r"\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:[Zz]|[+-]\d{2}:\d{2})"
)


def date_valid(value: str) -> bool:
    """``YYYY-MM-DD`` naming a real calendar date."""
    if _DATE.fullmatch(value) is None:
        return False
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True


def date_time_valid(value: str) -> bool:
    """RFC 3339: a date, a time, and an offset or ``Z``. A naive timestamp fails."""
    if _DATE_TIME.fullmatch(value) is None:
        return False
    try:
        datetime.fromisoformat(value.replace("z", "Z").replace("t", "T"))
    except ValueError:
        return False
    return True


VALIDATORS: Mapping[FormatId, Callable[[str], bool]] = {
    FormatId.NPI: npi_valid,
    FormatId.ICD10CM: icd10cm_valid,
    FormatId.CPT: cpt_valid,
    FormatId.EMAIL: email_valid,
    FormatId.URL: url_valid,
    FormatId.IBAN: iban_valid,
    FormatId.E164: e164_valid,
    FormatId.DATE: date_valid,
    FormatId.DATE_TIME: date_time_valid,
}

# --- which validator applies ----------------------------------------------------------------

JSON_SCHEMA_FORMATS: Mapping[str, FormatId] = {
    "date": FormatId.DATE,
    "date-time": FormatId.DATE_TIME,
    "email": FormatId.EMAIL,
    "idn-email": FormatId.EMAIL,
    "uri": FormatId.URL,
    "url": FormatId.URL,
    "iri": FormatId.URL,
}
"""JSON Schema ``format`` values we can check. Others are logged as not applying."""

NAME_HINTS: tuple[tuple[re.Pattern[str], FormatId], ...] = (
    (re.compile(r"(?:^|_)npi$"), FormatId.NPI),
    (re.compile(r"icd[-_]?10|(?:^|_)diagnosis_code$|^dx(?:_code)?$"), FormatId.ICD10CM),
    (re.compile(r"(?:^|_)cpt(?:_code)?$|(?:^|_)procedure_code$"), FormatId.CPT),
    (re.compile(r"(?:^|_)iban$"), FormatId.IBAN),
    (re.compile(r"(?:^|_)(?:phone|mobile|msisdn|e164)(?:_number)?$"), FormatId.E164),
    (re.compile(r"(?:^|_)e?mail(?:_address)?$"), FormatId.EMAIL),
    (re.compile(r"(?:^|_)(?:url|uri|link|href|website)$"), FormatId.URL),
    (re.compile(r"(?:^|_)(?:datetime|timestamp)$|_at$"), FormatId.DATE_TIME),
    (re.compile(r"(?:^|_)(?:date|dob)$"), FormatId.DATE),
)
"""Argument-name hints, matched on the lowercased name. A hint picks a validator, never a role."""


def format_from_name(name: str) -> FormatId | None:
    lowered = name.lower()
    for pattern, fmt in NAME_HINTS:
        if pattern.search(lowered) is not None:
            return fmt
    return None


def resolve_format(item: ScoringInput) -> tuple[FormatId | None, str]:
    """(validator, where it came from): ``x-clearance-format``, then ``format``, then the name."""
    schema = item.property_schema
    if schema is not None:
        explicit = schema.get(X_FORMAT_KEY)
        if explicit is not None:
            try:
                return FormatId(str(explicit)), X_FORMAT_KEY
            except ValueError as exc:
                known = ", ".join(f.value for f in FormatId)
                raise ChannelError(
                    f"tool {item.call.tool_name!r} argument {item.name!r}: {X_FORMAT_KEY} "
                    f"{explicit!r} is not a format Clearance validates (known: {known})"
                ) from exc
        declared = schema.get("format")
        if isinstance(declared, str):
            fmt = JSON_SCHEMA_FORMATS.get(declared)
            if fmt is not None:
                return fmt, "format"
            return None, f"format {declared!r} has no validator"
    hinted = format_from_name(item.name)
    if hinted is not None:
        return hinted, "name"
    return None, "no format"


CONSTRAINING_KEYS: frozenset[str] = frozenset(
    {
        "pattern", "enum", "const", "minLength", "maxLength", "minimum", "maximum",
        "exclusiveMinimum", "exclusiveMaximum", "multipleOf", "items", "prefixItems",
        "minItems", "maxItems", "uniqueItems", "properties", "required", "additionalProperties",
        "anyOf", "oneOf", "allOf", "not", "if", "$ref", "contains", "propertyNames",
    }
)  # fmt: skip
"""Schema keywords that actually constrain a value. ``type: string`` alone does not."""


def is_constraining(schema: Mapping[str, object]) -> bool:
    """True when conforming to ``schema`` says something: any real keyword, or a non-string type."""
    if CONSTRAINING_KEYS & set(schema):
        return True
    declared = schema.get("type")
    if isinstance(declared, str):
        return declared != "string"
    if isinstance(declared, list):
        return bool(declared) and all(t != "string" for t in declared)
    return False


# --- the channel -----------------------------------------------------------------------------


class SchemaChannel(Channel):
    """Conformance to the tool schema, then the format validator that applies."""

    channel_id: ClassVar[ChannelId] = ChannelId.SCHEMA

    def __init__(self) -> None:
        self._validators: dict[str, Draft202012Validator] = {}
        self._announced: set[tuple[str, str, str]] = set()

    def _validator(self, item: ScoringInput, schema: Mapping[str, object]) -> Draft202012Validator:
        key = hash_json(schema)
        cached = self._validators.get(key)
        if cached is not None:
            return cached
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise ChannelError(
                f"tool {item.call.tool_name!r} argument {item.name!r}: the tool schema is not "
                f"valid JSON Schema ({exc.message}); fix the tool's schema, not the call"
            ) from exc
        validator = Draft202012Validator(schema)
        self._validators[key] = validator
        return validator

    def _conforms(self, item: ScoringInput, schema: Mapping[str, object]) -> bool:
        validator = self._validator(item, schema)
        return not any(True for _ in validator.iter_errors(item.value))

    def _announce(self, item: ScoringInput, reason: str) -> None:
        key = (item.call.tool_name, item.name, reason)
        if key in self._announced:
            return
        self._announced.add(key)
        log.info(
            "no validator applies; schema channel scores 0.5",
            extra={
                "event": "channels.schema.uninformative",
                "tool": item.call.tool_name,
                "argument": item.name,
                "role": item.role.value,
                "reason": reason,
            },
        )

    def score(self, item: ScoringInput) -> ChannelScore:
        components: dict[str, float] = {}
        schema = item.property_schema
        if schema is not None:
            conforms = self._conforms(item, schema)
            components["conforms"] = 1.0 if conforms else 0.0
            if not conforms:
                return ChannelScore(
                    self.channel_id, 0.0, components, "does not conform to the tool schema"
                )
        fmt, source = resolve_format(item)
        if fmt is not None:
            if not isinstance(item.value, str):
                components["format_valid"] = 0.0
                return ChannelScore(
                    self.channel_id, 0.0, components, f"{fmt.value} expects a string"
                )
            valid = VALIDATORS[fmt](item.value)
            components["format_valid"] = 1.0 if valid else 0.0
            verdict = "valid" if valid else "invalid"
            return ChannelScore(
                self.channel_id,
                1.0 if valid else 0.0,
                components,
                f"{fmt.value} {verdict} (via {source})",
            )
        if schema is not None and is_constraining(schema):
            return ChannelScore(
                self.channel_id, 1.0, components, "conforms to a constraining schema"
            )
        reason = source if schema is None else f"{source}; schema constrains nothing"
        self._announce(item, reason)
        return self.uninformative("no validator applies", **components)
