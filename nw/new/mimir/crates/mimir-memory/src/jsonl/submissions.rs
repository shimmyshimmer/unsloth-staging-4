// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Submission keys name one request for a whole conversation, including
//! branches that are no longer active.
use super::{JsonlSessionStore, MimirError, Result, SessionEntry};

impl JsonlSessionStore {
    /// The request saved with `key` anywhere in this session's journal.
    ///
    /// # Errors
    /// Returns an error if the session cannot be read.
    pub async fn submitted_request(&self, session_id: &str, key: &str) -> Result<Option<String>> {
        crate::validate_session_id(session_id)?;
        let session_lock = self.session_lock(session_id);
        let _guard = session_lock.lock().await;
        let _read_guard = self.lock_session_read(session_id).await?;
        self.ensure_cached(session_id).await?;
        let cached = self.cached.lock();
        let session = cached
            .get(session_id)
            .ok_or_else(|| MimirError::Config(format!("Session '{session_id}' is not loaded")))?;
        Ok(session
            .entries
            .iter()
            .filter_map(SessionEntry::prompt_command)
            .find(|command| command.submission_key.as_deref() == Some(key))
            .map(|command| command.command_id.clone()))
    }
}
