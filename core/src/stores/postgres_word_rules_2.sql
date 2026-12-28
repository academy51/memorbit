-- Words are now saved in the form that all of their forms share, such as "dog" for
-- "dogs", so memories have to be indexed again. The next search of each user does it.
--
-- "indexed" now also says how the words were made. INDEXED in core/src/stores/index.rs
-- explains it.
DROP INDEX memorbit_records_unindexed;
CREATE INDEX memorbit_records_unindexed
    ON memorbit_records (user_id) WHERE indexed IS DISTINCT FROM version * 256 + 2;
INSERT INTO memorbit_upgrades (version) VALUES (4);
