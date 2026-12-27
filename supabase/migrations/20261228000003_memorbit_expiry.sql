-- When a memory stops being found. Null means never.
ALTER TABLE memorbit_records ADD COLUMN expires_at TIMESTAMPTZ;
CREATE INDEX memorbit_records_expiry
    ON memorbit_records (expires_at) WHERE expires_at IS NOT NULL;
-- A search has to see the new column without reading the memories themselves.
DROP INDEX memorbit_records_sketches;
CREATE INDEX memorbit_records_sketches ON memorbit_records (user_id, agent_id)
    INCLUDE (id, created_at, word_count, sketch, expires_at);
INSERT INTO memorbit_upgrades (version) VALUES (3);
