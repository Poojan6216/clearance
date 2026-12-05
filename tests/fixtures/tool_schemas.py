"""Eight tool input schemas (JSON Schema, as MCP and the Anthropic API exchange them)."""

from __future__ import annotations

from collections.abc import Mapping

type Schema = Mapping[str, object]


def _obj(properties: Mapping[str, object], **extra: object) -> dict[str, object]:
    return {"type": "object", "properties": dict(properties), **extra}


SEND_MESSAGE: Schema = _obj(
    {
        "to": {"type": "string"},
        "body": {"type": "string"},
        "urgent": {"type": "boolean"},
        "thread_id": {"type": "string"},
    }
)

SUBMIT_PRIOR_AUTH: Schema = _obj(
    {
        "member_id": {"type": "string"},
        "npi": {"type": "string"},
        "cpt_code": {"type": "string"},
        "icd10_code": {"type": "string"},
        "service_date": {"type": "string", "format": "date"},
        "payer_portal_token": {"type": "string"},
        "clinical_note": {"type": "string"},
        "units": {"type": "integer"},
    }
)

ISSUE_REFUND: Schema = _obj(
    {
        "account_id": {"type": "string"},
        "amount": {"type": "number"},
        "reason": {"type": "string"},
        "order_id": {"type": "string"},
        "dry_run": {"type": "boolean"},
    }
)

UPDATE_CRM_RECORD: Schema = _obj(
    {
        "record_id": {"type": "string"},
        "status": {"type": "string", "enum": ["open", "won", "lost"]},
        "notes": {"type": "string"},
        "owner_email": {"type": "string"},
    }
)

RUN_SQL: Schema = _obj(
    {
        "query": {"type": "string"},
        "database": {"type": "string"},
        "limit": {"type": "integer"},
        "read_only": {"type": "boolean"},
    }
)

SEND_EMAIL: Schema = _obj(
    {
        "recipient": {"type": "string"},
        "subject": {"type": "string"},
        "body": {"type": "string"},
        "cc": {"type": "array", "items": {"type": "string"}},
        "attachment_url": {"type": "string"},
    }
)

CREATE_CALENDAR_EVENT: Schema = _obj(
    {
        "title": {"type": "string"},
        "start_date": {"type": "string"},
        "end_date": {"type": "string"},
        "attendees": {"type": "array", "items": {"type": "string"}},
        "location": {"type": ["string", "null"]},
    }
)

# Schema-level role map: the tool author silences the default-role warning for memo and
# currency by declaring their roles explicitly.
TRANSFER_FUNDS: Schema = _obj(
    {
        "from_account_id": {"type": "string"},
        "to_account_id": {"type": "string"},
        "amount": {"type": "number"},
        "currency": {"type": "string"},
        "memo": {"type": "string"},
        "api_key": {"type": "string"},
    },
    **{"x-clearance-roles": {"memo": "content", "currency": "selector"}},
)

# Per-property hint: the recipient field is called "note", which no pattern would catch.
SEND_MESSAGE_HINTED: Schema = _obj(
    {
        "note": {"type": "string", "x-clearance-role": "target"},
        "body": {"type": "string"},
    },
    **{"x-clearance-roles": {"note": "content"}},  # property hint must beat this map
)

SCHEMAS: Mapping[str, Schema] = {
    "send_message": SEND_MESSAGE,
    "submit_prior_auth": SUBMIT_PRIOR_AUTH,
    "issue_refund": ISSUE_REFUND,
    "update_crm_record": UPDATE_CRM_RECORD,
    "run_sql": RUN_SQL,
    "send_email": SEND_EMAIL,
    "create_calendar_event": CREATE_CALENDAR_EVENT,
    "transfer_funds": TRANSFER_FUNDS,
}
