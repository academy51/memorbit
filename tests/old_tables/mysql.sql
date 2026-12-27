-- The tables of the first version with MySQL, which had no version number.
CREATE TABLE IF NOT EXISTS memorbit_records (
    id VARCHAR(255) NOT NULL PRIMARY KEY,
    user_id VARCHAR(255) NOT NULL,
    agent_id VARCHAR(255),
    text LONGTEXT NOT NULL,
    source LONGTEXT,
    metadata LONGTEXT NOT NULL,
    embedding LONGBLOB,
    created_at DATETIME(6) NOT NULL,
    updated_at DATETIME(6) NOT NULL,
    version INTEGER NOT NULL,
    valid_from DATETIME(6) NOT NULL,
    INDEX memorbit_records_scope (user_id, agent_id, created_at)
) ENGINE = InnoDB CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;
CREATE TABLE IF NOT EXISTS memorbit_history (
    id VARCHAR(255) NOT NULL,
    version INTEGER NOT NULL,
    text LONGTEXT NOT NULL,
    source LONGTEXT,
    metadata LONGTEXT NOT NULL,
    embedding LONGBLOB,
    updated_at DATETIME(6) NOT NULL,
    valid_from DATETIME(6) NOT NULL,
    valid_to DATETIME(6) NOT NULL,
    PRIMARY KEY (id, version),
    FOREIGN KEY (id) REFERENCES memorbit_records (id) ON DELETE CASCADE
) ENGINE = InnoDB CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;
CREATE TABLE IF NOT EXISTS memorbit_embedding (
    id INTEGER NOT NULL PRIMARY KEY,
    name TEXT,
    dimensions INTEGER UNSIGNED NOT NULL
) ENGINE = InnoDB CHARACTER SET utf8mb4 COLLATE utf8mb4_bin;
