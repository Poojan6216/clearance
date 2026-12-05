"""A tiny JSON-over-HTTP transport for the OpenAI-compatible and Ollama adapters (Phase 4.1).

The standard library is enough: one POST or GET, a JSON body, a timeout. Keeping the transport
behind a protocol lets the adapters be tested against a scripted transport with no network, and
keeps the dependency list where it is. Credentials never appear in logs; only the status.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from clearance.errors import ClearanceError


class TransportError(ClearanceError):
    """The request never produced an HTTP reply (connection refused, timeout, DNS)."""


@dataclass(frozen=True, slots=True)
class HttpReply:
    status: int
    body: object
    """The parsed JSON body, or the raw text when it did not parse."""

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    def mapping(self) -> Mapping[str, object]:
        if isinstance(self.body, Mapping):
            return self.body
        raise TransportError(f"HTTP {self.status}: body is not a JSON object")


class HttpJson(Protocol):
    def post(
        self, url: str, headers: Mapping[str, str], body: Mapping[str, object]
    ) -> HttpReply: ...

    def get(self, url: str, headers: Mapping[str, str]) -> HttpReply: ...


def _decode(status: int, raw: bytes) -> HttpReply:
    text = raw.decode("utf-8", errors="replace")
    try:
        return HttpReply(status, json.loads(text) if text.strip() else {})
    except json.JSONDecodeError:
        return HttpReply(status, text)


class UrllibJson:
    """The default transport. ``timeout`` is per request, in seconds."""

    def __init__(self, timeout: float = 120.0) -> None:
        self._timeout = timeout

    def _send(self, request: urllib.request.Request) -> HttpReply:
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:
                return _decode(response.status, response.read())
        except urllib.error.HTTPError as exc:
            return _decode(exc.code, exc.read())
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise TransportError(f"{request.full_url}: {exc}") from exc

    def post(self, url: str, headers: Mapping[str, str], body: Mapping[str, object]) -> HttpReply:
        data = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json", **headers},
            method="POST",
        )
        return self._send(request)

    def get(self, url: str, headers: Mapping[str, str]) -> HttpReply:
        request = urllib.request.Request(url, headers=dict(headers), method="GET")
        return self._send(request)
