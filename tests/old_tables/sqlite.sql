-- The tables of the first public version, which had no version number.
CREATE TABLE IF NOT EXISTS memorbit_records (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    agent_id TEXT,
    text TEXT NOT NULL,
    metadata TEXT NOT NULL,
    embedding BLOB,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    version INTEGER NOT NULL,
    valid_from TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS memorbit_records_scope
    ON memorbit_records (user_id, agent_id, created_at);
CREATE TABLE IF NOT EXISTS memorbit_history (
    id TEXT NOT NULL REFERENCES memorbit_records (id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    text TEXT NOT NULL,
    metadata TEXT NOT NULL,
    embedding BLOB,
    updated_at TEXT NOT NULL,
    valid_from TEXT NOT NULL,
    valid_to TEXT NOT NULL,
    PRIMARY KEY (id, version)
);
