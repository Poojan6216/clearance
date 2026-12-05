"""Strict reading of JSON objects: every field typed, every unknown key an error."""

from __future__ import annotations

from collections.abc import Mapping, Sequence


class StrictReader:
    """Pull typed fields out of a parsed JSON object and refuse anything unexpected.

    Every accessor raises ``ValueError`` naming ``<where>.<key>`` on a missing field or a wrong
    type. ``done()`` raises if any key was never read, so a record with an extra field cannot
    slip through.
    """

    def __init__(self, obj: object, where: str) -> None:
        if not isinstance(obj, Mapping):
            raise ValueError(f"{where} must be a JSON object, got {type(obj).__name__}")
        self._obj: Mapping[str, object] = obj
        self._where = where
        self._seen: set[str] = set()

    def raw(self, key: str) -> object:
        """The untyped value; the caller checks it."""
        if key not in self._obj:
            raise ValueError(f"{self._where}.{key} is missing")
        self._seen.add(key)
        return self._obj[key]

    def _wrong(self, key: str, expected: str, value: object) -> ValueError:
        return ValueError(
            f"{self._where}.{key} must be {expected}, got {type(value).__name__} {value!r}"
        )

    def string(self, key: str) -> str:
        value = self.raw(key)
        if not isinstance(value, str):
            raise self._wrong(key, "a string", value)
        return value

    def optional_string(self, key: str) -> str | None:
        value = self.raw(key)
        if value is not None and not isinstance(value, str):
            raise self._wrong(key, "a string or null", value)
        return value

    def integer(self, key: str) -> int:
        value = self.raw(key)
        if isinstance(value, bool) or not isinstance(value, int):
            raise self._wrong(key, "an integer", value)
        return value

    def optional_number(self, key: str) -> float | None:
        value = self.raw(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise self._wrong(key, "a number or null", value)
        return float(value)

    def array(self, key: str) -> Sequence[object]:
        value = self.raw(key)
        if not isinstance(value, list):
            raise self._wrong(key, "an array", value)
        items: Sequence[object] = value
        return items

    def mapping(self, key: str) -> Mapping[str, object]:
        value = self.raw(key)
        if not isinstance(value, Mapping):
            raise self._wrong(key, "an object", value)
        result: Mapping[str, object] = value
        return result

    def done(self) -> None:
        unknown = sorted(set(self._obj) - self._seen)
        if unknown:
            raise ValueError(f"{self._where} has unknown field(s): {', '.join(unknown)}")
