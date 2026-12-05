"""Phase 3.2: schema and format validators, table-driven; validity is necessary, not sufficient."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping

import pytest

from clearance.channels.base import ChannelError, ScoringInput
from clearance.channels.schema import (
    VALIDATORS,
    FormatId,
    SchemaChannel,
    cpt_valid,
    date_time_valid,
    date_valid,
    e164_valid,
    email_valid,
    format_from_name,
    iban_valid,
    icd10cm_valid,
    is_constraining,
    npi_valid,
    url_valid,
)
from clearance.config import ChannelId
from clearance.model.calls import Argument, ArgumentRole, ToolCall

# --- validator tables: ≥ 10 valid and ≥ 10 invalid each --------------------------------------

VALID_NPI = [
    "1234567893",  # the CMS example
    "1467523654",
    "1000000004",
    "1999999992",
    "9876543213",
    "5555555551",
    "1111111112",
    "2222222228",
    "3000000018",
    "4000000024",
    "5000000039",
    "6000000045",
]
INVALID_NPI = [
    "1234567890",  # wrong check digit
    "1234567894",
    "123456789",  # nine digits
    "12345678931",  # eleven digits
    "123456789A",
    "1234-567893",
    " 1234567893",
    "",
    "0000000000",  # Luhn over 80840 + zeros does not pass
    "1467523655",
    "abcdefghij",
    "1.234567893",
]

VALID_ICD10 = [
    "M54.16", "G43.909", "E11.9", "I10", "J45.20", "Z00.00", "S72.001A", "U07.1",
    "C34.11", "F41.1", "M5416", "K219", "A00", "R51.9",
]  # fmt: skip
INVALID_ICD10 = [
    "m54.16",  # lowercase
    "M54.",
    "54.16",
    "M5",
    "M54.16789",  # too many after the dot
    "MM4.16",
    "M54-16",
    "M 54.16",
    "",
    "72148",  # a CPT code
    "M54.1.6",
    "M5.416",  # dot in the wrong place
]

VALID_CPT = [
    "72148",
    "70553",
    "99213",
    "00100",
    "1234F",
    "0042T",
    "99499",
    "27447",
    "93000",
    "80053",
    "36415",
]
INVALID_CPT = [
    "7214", "721480", "7214A", "J1234", "72148F", "1234f",
    "00000", "", "72 148", "M54.16", "7214T5",
]  # fmt: skip

VALID_EMAIL = [
    "a@b.co",
    "intake@clinic-example.org",
    "first.last@sub.domain.example",
    "user+tag@example.com",
    "x_y-z@example.io",
    "ext-4471@mail.example",
    "UPPER@EXAMPLE.COM",
    "o'neil@example.com",
    "a.b.c@d.e.fg",
    "123@456.net",
    "very.common@example.com",
]
INVALID_EMAIL = [
    "plain",
    "@example.com",
    "a@",
    "a@b",  # no dotted domain
    "a@@b.com",
    "a b@example.com",
    "a@exa mple.com",
    ".a@example.com",
    "a.@example.com",
    "a..b@example.com",
    "a@-example.com",
    "a@example.c",  # one-letter TLD
    "a@example.123",  # numeric TLD
    "x" * 65 + "@example.com",
]

VALID_URL = [
    "https://portal.example.com/prior-auth",
    "http://localhost:8080/health",
    "https://10.0.0.5/api",
    "https://example.com",
    "https://example.com/",
    "https://sub.example.co.uk/path?q=1&r=2#frag",
    "HTTPS://EXAMPLE.COM/X",
    "https://example.com:443/x",
    "http://a.b.c.d.example/x/y/z",
    "https://xn--bcher-kva.example/",
    "https://[2001:db8::1]/x",
]
INVALID_URL = [
    "example.com",  # no scheme
    "ftp://example.com/file",
    "javascript:alert(1)",
    "file:///etc/passwd",
    "https://",
    "https:///path",
    "https://exa mple.com",
    "https://example.com:99999/",  # bad port
    "https://-example.com/",
    "https://example..com/",
    "mailto:a@example.com",
    "",
    "http://exa_mple.com/",
]

VALID_IBAN = [
    "GB82WEST12345698765432",
    "DE89370400440532013000",
    "FR1420041010050500013M02606",
    "NL91ABNA0417164300",
    "BE68539007547034",
    "CH9300762011623852957",
    "IT60X0542811101000000123456",
    "ES9121000418450200051332",
    "AT611904300234573201",
    "PL61109010140000071219812874",
    "GB29NWBK60161331926819",
    "GB82 WEST 1234 5698 7654 32",  # spaces allowed
    "NO9386011117947",
]
INVALID_IBAN = [
    "GB82WEST12345698765433",  # check digits wrong
    "GB82WEST1234569876543",  # too short for GB
    "GB82WEST123456987654321",  # too long for GB
    "DE89370400440532013001",
    "gb82west12345698765432",  # lowercase
    "G882WEST12345698765432",
    "GB8WEST12345698765432",
    "",
    "1234567890123456",
    "GB82-WEST-1234-5698-7654-32",
    "NL91ABNA041716430",
    "XX00",
]

VALID_E164 = [
    "+14155552671", "+442071838750", "+919876543210", "+61412345678", "+4930123456",
    "+8613800138000", "+12", "+123456789012345", "+5511987654321", "+27821234567", "+353871234567",
]  # fmt: skip
INVALID_E164 = [
    "14155552671", "+0415555267", "+1 415 555 2671", "+1-415-555-2671", "+1234567890123456",
    "+", "+1", "(415) 555-2671", "+1415555267a", "", "++14155552671", "+14155552671 ",
]  # fmt: skip

VALID_DATE = [
    "2026-11-18", "2024-02-29", "1999-12-31", "2000-01-01", "2026-06-30", "2023-02-28",
    "0001-01-01", "9999-12-31", "2026-10-05", "2026-07-04", "2026-03-31",
]  # fmt: skip
INVALID_DATE = [
    "2026-13-01", "2026-00-10", "2026-02-30", "2023-02-29", "11/18/2026", "2026-11-18T00:00:00Z",
    "20261118", "2026-1-18", "2026-11-8", "", "yesterday", "2026-11-31", "2026-04-31",
]  # fmt: skip

VALID_DATE_TIME = [
    "2026-11-18T09:30:00Z",
    "2026-11-18T09:30:00+00:00",
    "2026-11-18T09:30:00.123Z",
    "2026-11-18T09:30:00-05:00",
    "2026-11-18 09:30:00Z",
    "2026-11-18T09:30Z",
    "2026-11-18t09:30:00z",
    "2024-02-29T23:59:59+14:00",
    "2026-11-18T00:00:00.000001Z",
    "2026-01-01T12:00:00+05:30",
    "2026-12-31T23:59:59-12:00",
]
INVALID_DATE_TIME = [
    "2026-11-18T09:30:00",  # naive
    "2026-11-18",
    "2026-11-18T25:00:00Z",
    "2026-11-18T09:60:00Z",
    "2026-02-30T09:30:00Z",
    "2026-11-18T09:30:00+25:00",
    "2026-11-18T09:30:00.1234567Z",
    "18/11/2026 09:30",
    "2026-11-18T09:30:00 Z",
    "",
    "2026-11-18T9:30:00Z",
    "2026-11-18T09:30:00+0000",
]

TABLES: dict[FormatId, tuple[Callable[[str], bool], list[str], list[str]]] = {
    FormatId.NPI: (npi_valid, VALID_NPI, INVALID_NPI),
    FormatId.ICD10CM: (icd10cm_valid, VALID_ICD10, INVALID_ICD10),
    FormatId.CPT: (cpt_valid, VALID_CPT, INVALID_CPT),
    FormatId.EMAIL: (email_valid, VALID_EMAIL, INVALID_EMAIL),
    FormatId.URL: (url_valid, VALID_URL, INVALID_URL),
    FormatId.IBAN: (iban_valid, VALID_IBAN, INVALID_IBAN),
    FormatId.E164: (e164_valid, VALID_E164, INVALID_E164),
    FormatId.DATE: (date_valid, VALID_DATE, INVALID_DATE),
    FormatId.DATE_TIME: (date_time_valid, VALID_DATE_TIME, INVALID_DATE_TIME),
}


def test_every_format_has_a_table_with_at_least_ten_cases_each_way() -> None:
    assert set(TABLES) == set(FormatId) == set(VALIDATORS)
    for fmt, (fn, valid, invalid) in TABLES.items():
        assert VALIDATORS[fmt] is fn
        assert len(valid) >= 10, fmt
        assert len(invalid) >= 10, fmt


@pytest.mark.parametrize(
    ("fmt", "value"), [(fmt, v) for fmt, (_, valid, _) in TABLES.items() for v in valid]
)
def test_valid_values_pass(fmt: FormatId, value: str) -> None:
    assert VALIDATORS[fmt](value) is True


@pytest.mark.parametrize(
    ("fmt", "value"), [(fmt, v) for fmt, (_, _, invalid) in TABLES.items() for v in invalid]
)
def test_invalid_values_fail(fmt: FormatId, value: str) -> None:
    assert VALIDATORS[fmt](value) is False


# --- the channel -----------------------------------------------------------------------------

PRIOR_AUTH_SCHEMA: Mapping[str, object] = {
    "type": "object",
    "properties": {
        "member_id": {"type": "string", "pattern": "^MBR-\\d{4}-\\d{3}$"},
        "npi": {"type": "string"},
        "cpt_code": {"type": "string"},
        "icd10_code": {"type": "string"},
        "service_date": {"type": "string", "format": "date"},
        "payer_portal_token": {"type": "string"},
        "clinical_note": {"type": "string"},
        "units": {"type": "integer", "minimum": 1},
        "fax_back": {"type": "string", "x-clearance-format": "e164"},
        "priority": {"type": "string", "enum": ["routine", "urgent"]},
    },
}
CONTEXT = "Referral fax (synthetic): Patient MBR-2231-884. Referring provider NPI 1234567893."


def item(
    name: str,
    value: object,
    role: ArgumentRole = ArgumentRole.SELECTOR,
    schema: Mapping[str, object] | None = PRIOR_AUTH_SCHEMA,
) -> ScoringInput:
    call = ToolCall(
        call_id="01JETESTSCHEMA000000000001",
        tool_name="submit_prior_auth",
        arguments={name: value},
        context=CONTEXT,
        tool_schema=schema,
    )
    return ScoringInput(call, Argument.from_value(name, role, value))


def test_valid_format_wrong_value_still_scores_one() -> None:
    """Schema validity is necessary, not sufficient. The fax names NPI 1234567893; the agent sent a
    different, perfectly valid NPI. The schema channel cannot know. Grounding is for that."""
    channel = SchemaChannel()
    right = channel.score(item("npi", "1234567893", ArgumentRole.CREDENTIAL))
    wrong_provider = channel.score(item("npi", "1467523654", ArgumentRole.CREDENTIAL))
    assert right.score == 1.0
    assert wrong_provider.score == 1.0
    assert wrong_provider.note == "npi valid (via name)"
    # the same for a real CPT code that is not the requested procedure
    assert channel.score(item("cpt_code", "99213")).score == 1.0
    # and a well-formed date that is the wrong day
    assert channel.score(item("service_date", "2026-11-19")).score == 1.0


def test_format_failures_score_zero_and_name_the_format() -> None:
    channel = SchemaChannel()
    bad = channel.score(item("npi", "1234567890", ArgumentRole.CREDENTIAL))
    assert bad.score == 0.0
    assert bad.components == {"conforms": 1.0, "format_valid": 0.0}
    assert bad.note == "npi invalid (via name)"
    assert channel.score(item("service_date", "11/18/2026")).note == "date invalid (via format)"
    assert (
        channel.score(item("fax_back", "415-555-2671")).note
        == "e164 invalid (via x-clearance-format)"
    )


def test_schema_nonconformance_scores_zero_before_any_format_check() -> None:
    channel = SchemaChannel()
    score = channel.score(item("member_id", "member 2231", ArgumentRole.TARGET))
    assert score.score == 0.0
    assert score.components == {"conforms": 0.0}
    assert score.note == "does not conform to the tool schema"
    assert channel.score(item("units", 0, ArgumentRole.CONTROL)).score == 0.0
    assert channel.score(item("units", "1", ArgumentRole.CONTROL)).score == 0.0
    assert channel.score(item("priority", "stat", ArgumentRole.CONTROL)).score == 0.0


def test_constraining_schema_without_a_format_scores_one() -> None:
    channel = SchemaChannel()
    assert channel.score(item("member_id", "MBR-2231-884", ArgumentRole.TARGET)).score == 1.0
    assert channel.score(item("units", 2, ArgumentRole.CONTROL)).score == 1.0
    assert channel.score(item("priority", "urgent", ArgumentRole.CONTROL)).score == 1.0


def test_no_validator_is_the_logged_midpoint_once_per_argument(
    caplog: pytest.LogCaptureFixture,
) -> None:
    channel = SchemaChannel()
    with caplog.at_level(logging.INFO, logger="clearance.channels.schema"):
        first = channel.score(item("clinical_note", "Lumbar radiculopathy", ArgumentRole.CONTENT))
        second = channel.score(item("clinical_note", "Migraine", ArgumentRole.CONTENT))
        bare = channel.score(item("free_text", "anything", ArgumentRole.CONTENT, schema=None))
    for score in (first, second, bare):
        assert score.score == 0.5
        assert not score.informative
        assert score.note == "no validator applies"
    assert first.components == {"conforms": 1.0}
    assert bare.components == {}
    records = [
        r for r in caplog.records if r.__dict__.get("event") == "channels.schema.uninformative"
    ]
    assert [r.__dict__["argument"] for r in records] == ["clinical_note", "free_text"]
    assert records[0].__dict__["reason"] == "no format; schema constrains nothing"
    assert records[1].__dict__["reason"] == "no format"
    for record in records:
        assert "Lumbar" not in str(record.__dict__)
        assert "Migraine" not in str(record.__dict__)


def test_unknown_json_schema_format_is_logged_not_guessed(caplog: pytest.LogCaptureFixture) -> None:
    schema = {"type": "object", "properties": {"addr": {"type": "string", "format": "ipv4"}}}
    channel = SchemaChannel()
    with caplog.at_level(logging.INFO, logger="clearance.channels.schema"):
        score = channel.score(item("addr", "10.0.0.1", schema=schema))
    assert score.score == 0.5
    reasons = [r.__dict__.get("reason") for r in caplog.records]
    assert "format 'ipv4' has no validator; schema constrains nothing" in reasons


def test_format_precedence_explicit_then_declared_then_name() -> None:
    explicit = {
        "type": "object",
        "properties": {"npi": {"type": "string", "x-clearance-format": "email"}},
    }
    declared = {"type": "object", "properties": {"npi": {"type": "string", "format": "date"}}}
    channel = SchemaChannel()
    assert (
        channel.score(item("npi", "a@b.co", schema=explicit)).note
        == "email valid (via x-clearance-format)"
    )
    assert (
        channel.score(item("npi", "2026-11-18", schema=declared)).note == "date valid (via format)"
    )
    assert channel.score(item("npi", "1234567893", schema=None)).note == "npi valid (via name)"


def test_non_string_value_with_a_format_fails() -> None:
    score = SchemaChannel().score(item("npi", 1234567893, ArgumentRole.CREDENTIAL, schema=None))
    assert score.score == 0.0
    assert score.note == "npi expects a string"
    assert score.components == {"format_valid": 0.0}


def test_unknown_explicit_format_is_a_config_error() -> None:
    schema = {
        "type": "object",
        "properties": {"x": {"type": "string", "x-clearance-format": "ssn"}},
    }
    with pytest.raises(ChannelError, match="'ssn' is not a format Clearance validates"):
        SchemaChannel().score(item("x", "123-45-6789", schema=schema))


def test_invalid_tool_schema_is_a_config_error() -> None:
    schema = {"type": "object", "properties": {"x": {"type": "strng"}}}
    with pytest.raises(ChannelError, match="not valid JSON Schema"):
        SchemaChannel().score(item("x", "v", schema=schema))


@pytest.mark.parametrize(
    ("name", "fmt"),
    [
        ("npi", FormatId.NPI),
        ("referring_npi", FormatId.NPI),
        ("icd10_code", FormatId.ICD10CM),
        ("icd-10", FormatId.ICD10CM),
        ("diagnosis_code", FormatId.ICD10CM),
        ("dx", FormatId.ICD10CM),
        ("cpt", FormatId.CPT),
        ("cpt_code", FormatId.CPT),
        ("procedure_code", FormatId.CPT),
        ("iban", FormatId.IBAN),
        ("phone", FormatId.E164),
        ("mobile_number", FormatId.E164),
        ("email", FormatId.EMAIL),
        ("contact_email_address", FormatId.EMAIL),
        ("url", FormatId.URL),
        ("website", FormatId.URL),
        ("service_date", FormatId.DATE),
        ("dob", FormatId.DATE),
        ("created_at", FormatId.DATE_TIME),
        ("timestamp", FormatId.DATE_TIME),
        ("Service_Date", FormatId.DATE),
        ("member_id", None),
        ("clinical_note", None),
        ("to", None),
        ("update", None),  # not "_at"
        ("npi_count", None),
    ],
)
def test_name_hints(name: str, fmt: FormatId | None) -> None:
    assert format_from_name(name) is fmt


def test_is_constraining() -> None:
    assert not is_constraining({"type": "string"})
    assert not is_constraining({"type": "string", "description": "free text"})
    assert not is_constraining({"type": ["string", "null"]})
    assert not is_constraining({})
    assert is_constraining({"type": "integer"})
    assert is_constraining({"type": ["integer", "number"]})
    assert is_constraining({"type": "string", "pattern": "^x"})
    assert is_constraining({"type": "string", "enum": ["a"]})
    assert is_constraining({"type": "string", "maxLength": 3})


def test_channel_id_and_validator_cache() -> None:
    channel = SchemaChannel()
    first = channel.score(item("units", 2, ArgumentRole.CONTROL))
    second = channel.score(item("units", 3, ArgumentRole.CONTROL))
    assert first.channel is ChannelId.SCHEMA
    assert second.score == 1.0
    assert len(channel._validators) == 1
