-- Remembers which upgrades these tables have had, so that a newer memorbit runs
-- only the ones that are missing.
CREATE TABLE IF NOT EXISTS memorbit_upgrades (
    version INTEGER PRIMARY KEY,
    upgraded_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
DO $$ BEGIN
    IF EXISTS (SELECT FROM pg_roles WHERE rolname = 'anon') THEN
        ALTER TABLE memorbit_upgrades ENABLE ROW LEVEL SECURITY;
    END IF;
END $$;
INSERT INTO memorbit_upgrades (version) VALUES (1) ON CONFLICT DO NOTHING;
