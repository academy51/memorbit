//! The built-in backends.

mod closable;
mod in_memory;
#[cfg(any(
    feature = "mongodb",
    feature = "mysql",
    feature = "postgres",
    feature = "redis",
    feature = "sqlite"
))]
// Postgres does part of this in SQL, and Redis does not need all of it.
#[cfg_attr(not(any(feature = "mongodb", feature = "mysql", feature = "sqlite")), allow(dead_code))]
mod index;
#[cfg(feature = "mongodb")]
mod mongodb;
#[cfg(feature = "mysql")]
mod mysql;
#[cfg(feature = "postgres")]
mod postgres;
#[cfg(feature = "redis")]
mod redis;
#[cfg(feature = "sqlite")]
mod sqlite;
#[cfg(any(feature = "mysql", feature = "postgres", feature = "sqlite"))]
mod upgrades;

pub use closable::ClosableStore;
pub use in_memory::InMemoryStore;
#[cfg(feature = "mongodb")]
pub use mongodb::{MongoOptions, MongoStore};
#[cfg(feature = "mysql")]
pub use mysql::{MySqlOptions, MySqlStore};
#[cfg(feature = "postgres")]
pub use postgres::{PostgresOptions, PostgresStore};
#[cfg(feature = "redis")]
pub use redis::{RedisOptions, RedisStore};
#[cfg(feature = "sqlite")]
pub use sqlite::SqliteStore;

/// Embeddings as little-endian bytes, for databases without a vector type.
#[cfg(any(feature = "mongodb", feature = "mysql", feature = "redis", feature = "sqlite"))]
fn pack(vector: &[f32]) -> Vec<u8> {
    vector.iter().flat_map(|value| value.to_le_bytes()).collect()
}

#[cfg(any(feature = "mongodb", feature = "mysql", feature = "redis", feature = "sqlite"))]
fn unpack(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks().0.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect()
}
