use crate::Access;

pub type BoxError = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T, E = Error> = std::result::Result<T, E>;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The caller passed something unusable, such as an empty user id.
    #[error("{0}")]
    Invalid(String),
    #[error("embedder failed: {}", chain(.0))]
    Embedder(BoxError),
    /// The model failed, or gave an answer that cannot be used. Nothing was saved.
    #[error("model failed: {}", chain(.0))]
    Model(BoxError),
    #[error("storage failed: {}", chain(.0))]
    Storage(BoxError),
    /// The access check said no. Nothing was read or changed.
    #[error("{}", denied(.0))]
    Denied(Access),
    /// The access check gave no answer, which counts as no.
    #[error("access denied, because the check failed: {}", chain(.0))]
    AccessCheck(BoxError),
}

impl Error {
    pub fn storage(error: impl Into<BoxError>) -> Self {
        Self::Storage(error.into())
    }
}

fn denied(access: &Access) -> String {
    let Access { user_id, action, space, .. } = access;
    let action = action.as_str();
    match space {
        Some(space) => format!("{user_id:?} may not {action} memories in the space {space:?}"),
        None => format!("{user_id:?} may not {action} their own memories"),
    }
}

/// Database drivers put the useful part of the message in the error's source.
fn chain(error: &BoxError) -> String {
    let mut message = error.to_string();
    let mut source = error.source();
    while let Some(cause) = source {
        let cause_message = cause.to_string();
        if !message.contains(&cause_message) {
            message = format!("{message}: {cause_message}");
        }
        source = cause.source();
    }
    message
}
