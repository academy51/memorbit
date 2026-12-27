//! Keeps the tables of a database at the version this code expects.
//!
//! Each store has a list called UPGRADES. Its first entry creates version 1 of the
//! tables, the second changes version 1 into 2, and so on. The database remembers
//! the ones it has had in the table memorbit_upgrades.
//!
//! To change the tables, add an entry to every list and leave the old ones alone:
//! someone's database has already had them. A process with the previous version
//! may still be using the tables, so only add things, and let new columns be null.

use crate::{Error, Result};

/// Says whether a database at version `found` needs upgrading to `known`.
pub(super) fn needed(found: usize, known: usize) -> Result<bool> {
    if found > known {
        return Err(Error::storage(format!(
            "a newer memorbit has upgraded this database to version {found}, and this one only \
             knows version {known}; install the newer memorbit"
        )));
    }
    Ok(found < known)
}

/// The error for a store that may not change the tables but would have to.
#[cfg(any(feature = "mysql", feature = "postgres"))]
pub(super) fn not_allowed(found: usize, known: usize) -> Error {
    Error::storage(format!(
        "this database's tables are at version {found} and memorbit needs version {known}; \
         connect once with create_table on, as a user who may change tables, or on Supabase run \
         the new files from memorbit's supabase/migrations folder"
    ))
}
