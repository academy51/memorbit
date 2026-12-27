-- What a search needs, so that it does not have to read every memory. memorbit
-- fills these columns; how is explained in core/src/stores/index.rs.
--
-- "indexed" is the version of the record that they were made from. It is empty
-- for older memories, and falls behind when an older memorbit is still writing.
-- The next search of that user then catches up.
ALTER TABLE memorbit_records
    ADD COLUMN indexed INTEGER,
    ADD COLUMN words BIGINT[],
    ADD COLUMN word_count INTEGER,
    ADD COLUMN sketch BIT VARYING;
-- Without fastupdate, a search never has to read through a list of new entries.
CREATE INDEX memorbit_records_word_keys
    ON memorbit_records USING gin (words) WITH (fastupdate = off);
-- Holds all that is needed to compare a user's memories without reading them.
CREATE INDEX memorbit_records_sketches
    ON memorbit_records (user_id, agent_id) INCLUDE (id, created_at, word_count, sketch);
CREATE INDEX memorbit_records_unindexed
    ON memorbit_records (user_id) WHERE indexed IS DISTINCT FROM version;
INSERT INTO memorbit_upgrades (version) VALUES (2);
