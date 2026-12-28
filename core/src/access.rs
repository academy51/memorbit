//! Asks the app's own access system before memories are touched, and names the owner
//! that a shared space has in the database.

use crate::{BoxError, Error, Result, Scope};

/// The owner of a space's memories in the database is this and the name of the space.
/// `Memory` refuses it as a user id, so that no user can pass for a space.
const SPACE_OWNER: &str = "memorbit:space:";

/// What someone wants to do with memories.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    /// Search, list or get memories, or read their history.
    Read,
    /// Add or change memories.
    Write,
    /// Forget memories.
    Delete,
}

impl Action {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Read => "read",
            Self::Write => "write",
            Self::Delete => "delete",
        }
    }
}

/// The question that an [`AccessCheck`] answers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Access {
    /// Who asks.
    pub user_id: String,
    pub action: Action,
    /// The shared space they want to use, or `None` for their own memories.
    pub space: Option<String>,
    pub agent_id: Option<String>,
}

/// Decides whether to allow something, usually by asking an access system.
///
/// Return `Ok(false)` to deny it. An error denies it too.
pub type AccessCheck = Box<dyn Fn(&Access) -> Result<bool, BoxError> + Send + Sync>;

/// Asks about each action, and returns the scope to use in the store.
pub(crate) fn enter(
    check: Option<&AccessCheck>,
    scope: &Scope,
    actions: &[Action],
) -> Result<Scope> {
    if scope.user_id.starts_with(SPACE_OWNER) {
        return Err(Error::Invalid(format!("user_id must not start with {SPACE_OWNER}")));
    }
    match check {
        None if scope.space.is_some() => {
            return Err(Error::Invalid(
                "a space needs an access check, and this memory has none".into(),
            ));
        }
        None => {}
        Some(check) => {
            for &action in actions {
                let Scope { user_id, agent_id, space } = scope.clone();
                let access = Access { user_id, action, space, agent_id };
                if !check(&access).map_err(Error::AccessCheck)? {
                    return Err(Error::Denied(access));
                }
            }
        }
    }
    let user_id = match &scope.space {
        None => scope.user_id.clone(),
        Some(space) => format!("{SPACE_OWNER}{space}"),
    };
    Ok(Scope { user_id, agent_id: scope.agent_id.clone(), space: None })
}

/// The space that the owner of a record stands for.
pub(crate) fn space_of(owner: &str) -> Option<&str> {
    owner.strip_prefix(SPACE_OWNER)
}
