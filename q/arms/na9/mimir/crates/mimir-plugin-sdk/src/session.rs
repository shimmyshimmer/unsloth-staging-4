// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Session-control policy the raw interface leaves to each plugin.

use crate::{
    CallContext,
    raw::session_control::{self, Notice, SessionError},
};

impl SessionError {
    /// A person-readable explanation of this error.
    #[must_use]
    pub fn message(&self) -> String {
        match self {
            Self::Closed => "session has closed".into(),
            Self::NotReady => "session is not ready yet".into(),
            Self::Cancelled => "session operation cancelled".into(),
            Self::NotFound(message)
            | Self::Busy(message)
            | Self::Invalid(message)
            | Self::Failed(message) => message.clone(),
        }
    }
}

/// Lets `?` carry a session error into a plugin's text error.
impl From<SessionError> for String {
    fn from(error: SessionError) -> Self {
        error.message()
    }
}

/// Queue `notice` for the model of the session this call belongs to.
///
/// Returns `Ok(false)` when there is no live session to notify: the call is
/// not tied to one, or that session closed. Any other failure, including a
/// session that is still starting, is an error.
///
/// # Errors
/// Returns the session's error when it exists but cannot take the notice.
pub fn notify_current(context: &CallContext, notice: &Notice) -> Result<bool, SessionError> {
    let session = match session_control::current(context) {
        Ok(Some(session)) => session,
        Ok(None) | Err(SessionError::Closed) => return Ok(false),
        Err(error) => return Err(error),
    };
    match session.notify(notice) {
        Ok(()) => Ok(true),
        Err(SessionError::Closed) => Ok(false),
        Err(error) => Err(error),
    }
}
