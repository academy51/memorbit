"""What the stores written in Python have in common."""

from __future__ import annotations

import json
import random
import re
import time
from abc import abstractmethod
from base64 import b64decode, b64encode
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from struct import pack, unpack
from typing import Any

from ._core import Changes
from ._custom import CustomStore
from ._models import Record, Revision, Scope

_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class Current:
    """A current record as it was read. tag changes whenever the saved one does."""

    record: Record
    tag: Any


class VersionedStore(CustomStore):
    """Updates and deletes for databases without locks.

    A change is worked out from the record as it was read, and saved only if the
    record is still the same. If not, it starts again from the newer one. One of
    the competing changes always succeeds, so this ends.
    """

    @abstractmethod
    def _read(self, id: str, scope: Scope) -> Current | None:
        """Read a current record, always the latest one."""

    @abstractmethod
    def _replaced(self, current: Current) -> list[Record]:
        """Read the replaced versions of a record, newest first."""

    @abstractmethod
    def _save(self, old: Current, revision: Revision) -> bool:
        """Save a revision as one step. Return False if the record has changed."""

    @abstractmethod
    def _remove(self, old: Current) -> bool:
        """Delete a record with its versions. Return False if it has changed."""

    def get(self, id: str, scope: Scope) -> Record | None:
        found = self._find_lasting(id, scope)
        return found.record if found else None

    def history(self, id: str, scope: Scope) -> list[Record]:
        found = self._find(id, scope)
        return [found.record, *self._replaced(found)] if found else []

    def update(self, id: str, scope: Scope, changes: Changes) -> Record | None:
        while found := self._find_lasting(id, scope):
            revision = found.record.revise(changes)
            if self._save(found, revision):
                return revision.current
            pause()
        return None

    def delete(self, id: str, scope: Scope) -> bool:
        while found := self._find(id, scope):
            if self._remove(found):
                return True
            pause()
        return False

    def _delete_if_expired(self, id: str, scope: Scope, now: datetime) -> bool:
        # What an index said may be out of date, so look at the record itself.
        while (found := self._find(id, scope)) and is_expired(found.record, now):
            if self._remove(found):
                return True
            pause()
        return False

    def _find_lasting(self, id: str, scope: Scope) -> Current | None:
        found = self._find(id, scope)
        return found if found and not is_expired(found.record, utc_now()) else None

    def _find(self, id: str, scope: Scope) -> Current | None:
        # Every saved id is a UUID without hyphens. Others can't exist, and may
        # hold characters that mean something in a database's address or key.
        return self._read(id, scope) if re.fullmatch("[0-9a-f]{32}", id) else None


def pause() -> None:
    time.sleep(random.uniform(0, 0.02))


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def is_expired(record: Record, now: datetime) -> bool:
    return record.expires_at is not None and record.expires_at <= now


def newest_first(records: list[Record]) -> list[Record]:
    return sorted(records, key=lambda record: (record.created_at, record.id), reverse=True)


def version_fields(record: Record) -> dict[str, Any]:
    """The fields that can differ between versions of one memory."""
    return {
        "text": record.text,
        "source": record.source,
        # Text, because these databases change large numbers.
        "metadata": json.dumps(record.metadata, ensure_ascii=False),
        "embedding": record.embedding and pack_vector(record.embedding),
        "updated_at": to_micros(record.updated_at),
        "version": record.version,
        "valid_from": to_micros(record.valid_from),
        "valid_to": record.valid_to and to_micros(record.valid_to),
    }


def read_version(
    fields: dict[str, Any],
    *,
    id: str,
    user_id: str,
    agent_id: str | None,
    created_at: datetime,
    expires_at: Any = None,
) -> Record:
    embedding, valid_to = fields.get("embedding"), fields.get("valid_to")
    return Record(
        id=id,
        user_id=user_id,
        agent_id=agent_id,
        created_at=created_at,
        text=fields["text"],
        source=fields.get("source"),
        metadata=json.loads(fields["metadata"]),
        embedding=None if embedding is None else unpack_vector(embedding),
        updated_at=from_micros(fields["updated_at"]),
        version=int(fields["version"]),
        valid_from=from_micros(fields["valid_from"]),
        valid_to=None if valid_to is None else from_micros(valid_to),
        expires_at=None if expires_at is None else from_micros(expires_at),
    )


def read_replaced(fields: dict[str, Any], current: Record) -> Record:
    return read_version(
        fields,
        id=current.id,
        user_id=current.user_id,
        agent_id=current.agent_id,
        created_at=current.created_at,
    )


def pack_vector(vector: list[float]) -> str:
    return b64encode(pack_bytes(vector)).decode()


def pack_bytes(vector: list[float]) -> bytes:
    return pack(f"<{len(vector)}f", *vector)


def unpack_vector(saved: str | bytes) -> list[float]:
    data = b64decode(saved) if isinstance(saved, str) else saved
    return list(unpack(f"<{len(data) // 4}f", data))


def to_micros(time: datetime) -> int:
    return (time - _EPOCH) // timedelta(microseconds=1)


def from_micros(micros: Any) -> datetime:
    return _EPOCH + timedelta(microseconds=int(micros))
