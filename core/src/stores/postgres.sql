-- Replaced versions live in their own table, so searches never read them, and
-- the foreign key deletes them together with their record.
--
-- Supabase can serve tables over a public web API through its "anon" role. Row
-- level security with no policies keeps memories out of that API. The tables'
-- owner, which is the role memorbit connects as, is not affected.
CREATE TABLE IF NOT EXISTS memorbit_records (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    agent_id TEXT,
    text TEXT NOT NULL,
    source TEXT,
    metadata JSON NOT NULL,
    embedding REAL[],
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    version INTEGER NOT NULL,
    valid_from TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS memorbit_records_scope
    ON memorbit_records (user_id, agent_id, created_at);
CREATE TABLE IF NOT EXISTS memorbit_history (
    id TEXT NOT NULL REFERENCES memorbit_records (id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    text TEXT NOT NULL,
    source TEXT,
    metadata JSON NOT NULL,
    embedding REAL[],
    updated_at TIMESTAMPTZ NOT NULL,
    valid_from TIMESTAMPTZ NOT NULL,
    valid_to TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (id, version)
);
CREATE TABLE IF NOT EXISTS memorbit_embedding (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    name TEXT,
    dimensions INTEGER NOT NULL
);
DO $$ BEGIN
    IF EXISTS (SELECT FROM pg_roles WHERE rolname = 'anon') THEN
        ALTER TABLE memorbit_records ENABLE ROW LEVEL SECURITY;
        ALTER TABLE memorbit_history ENABLE ROW LEVEL SECURITY;
        ALTER TABLE memorbit_embedding ENABLE ROW LEVEL SECURITY;
    END IF;
END $$;
