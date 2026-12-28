"""A storage backend written in Python, as a pattern for your own database.

It keeps everything in dicts behind one lock. With a real database, the lock
becomes a transaction and the scope check becomes part of each query.
"""

from datetime import datetime, timezone
from threading import Lock

from memorbit import Changes, CustomStore, EmbeddingModel, Record, Scope


class DictStore(CustomStore):
    def __init__(self) -> None:
        self.lock = Lock()
        self.versions: dict[str, list[Record]] = {}  # newest first
        self.model: EmbeddingModel | None = None

    def insert(self, record: Record) -> None:
        with self.lock:
            if record.id in self.versions:
                raise ValueError("a memory with this id already exists")
            self.versions[record.id] = [record]

    def get(self, id: str, scope: Scope) -> Record | None:
        with self.lock:
            versions = self.versions.get(id)
            return versions[0] if versions and is_visible(versions[0], scope) else None

    def recent(self, scope: Scope, limit: int | None) -> list[Record]:
        with self.lock:
            found = [v[0] for v in self.versions.values() if is_visible(v[0], scope)]
        return sorted(found, key=lambda r: (r.created_at, r.id), reverse=True)[:limit]

    def history(self, id: str, scope: Scope) -> list[Record]:
        with self.lock:
            versions = self.versions.get(id)
            return list(versions) if versions and in_scope(versions[0], scope) else []

    def update(self, id: str, scope: Scope, changes: Changes) -> Record | None:
        with self.lock:
            versions = self.versions.get(id)
            if not versions or not is_visible(versions[0], scope):
                return None
            revision = versions[0].revise(changes)
            versions[0] = revision.current
            if revision.replaced:
                versions.insert(1, revision.replaced)
            return revision.current

    def delete(self, id: str, scope: Scope) -> bool:
        with self.lock:
            versions = self.versions.get(id)
            if not versions or not in_scope(versions[0], scope):
                return False
            del self.versions[id]
            return True

    def delete_all(self, user_id: str, agent_id: str | None) -> int:
        with self.lock:
            doomed = [
                id
                for id, (record, *_) in self.versions.items()
                if record.user_id == user_id and agent_id in (None, record.agent_id)
            ]
            for id in doomed:
                del self.versions[id]
            return len(doomed)

    def delete_expired(self, now: datetime) -> int:
        with self.lock:
            doomed = [id for id, (record, *_) in self.versions.items() if is_over(record, now)]
            for id in doomed:
                del self.versions[id]
            return len(doomed)

    def unembedded(self) -> list[Record]:
        now = datetime.now(timezone.utc)
        with self.lock:
            current = [record for record, *_ in self.versions.values()]
        return [r for r in current if r.embedding is None and not is_over(r, now)]

    def register_embedding(self, model: EmbeddingModel) -> EmbeddingModel:
        with self.lock:
            self.model = self.model or model
            return self.model


def in_scope(record: Record, scope: Scope) -> bool:
    return record.user_id == scope.user_id and record.agent_id in (None, scope.agent_id)


def is_visible(record: Record, scope: Scope) -> bool:
    return in_scope(record, scope) and not is_over(record, datetime.now(timezone.utc))


def is_over(record: Record, now: datetime) -> bool:
    return record.expires_at is not None and record.expires_at <= now
