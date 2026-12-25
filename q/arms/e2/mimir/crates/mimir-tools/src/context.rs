// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{
    runtime_state::ToolRuntimeState,
    tool_updates::{ToolUpdate, ToolUpdateEmitter},
};
use mimir_types::SessionMode;
use std::path::PathBuf;
use std::sync::Arc;

use std::time::Duration;
use tokio::time::Instant;

// ─── Tool context ────────────────────────────────────────────────────────────

/// Immutable monotonic deadline granted to one tool invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InvocationDeadline {
    deadline: Instant,
}

impl InvocationDeadline {
    /// Creates a deadline from an absolute monotonic instant.
    #[must_use]
    pub fn new(deadline: Instant) -> Self {
        Self { deadline }
    }

    /// Returns the absolute monotonic deadline.
    #[must_use]
    pub const fn instant(self) -> Instant {
        self.deadline
    }

    /// Returns time remaining, saturated at zero.
    #[must_use]
    pub fn remaining(self) -> Duration {
        self.deadline.saturating_duration_since(Instant::now())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum ShellOutputStream {
    Stdout,
    Stderr,
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ShellOutputDelta {
    pub tool_call_id: String,
    pub stream: ShellOutputStream,
    pub bytes: Vec<u8>,
}

#[derive(Clone)]
pub struct ToolContext {
    pub working_dir: PathBuf,
    pub session_id: String,
    pub cancel_token: tokio_util::sync::CancellationToken,
    /// Parent model tool-call identifier for this specific invocation.
    pub tool_call_id: Option<String>,
    /// Session-unique host identity, independent of provider call IDs.
    pub invocation_id: Option<String>,

    /// Deadline granted to this invocation, when the parent run is bounded.
    pub invocation_deadline: Option<InvocationDeadline>,
    /// Coarse mode captured for this request/tool invocation.
    pub session_mode: SessionMode,
    pub tool_runtime: ToolRuntimeState,
    pub extensions: Extensions,
}

impl ToolContext {
    /// Emits a transient invocation update when this context has a live sink.
    pub fn report(&self, update: ToolUpdate) {
        if !self.cancel_token.is_cancelled()
            && self
                .invocation_deadline
                .is_none_or(|deadline| !deadline.remaining().is_zero())
            && let Some(emitter) = self.extensions.get::<ToolUpdateEmitter>()
        {
            emitter.emit(update);
        }
    }

    pub fn report_progress(&self, text: impl Into<String>) {
        self.report(ToolUpdate::Progress(text.into()));
    }

    pub fn report_output(&self, stream: ShellOutputStream, bytes: Vec<u8>) {
        self.report(ToolUpdate::Output { stream, bytes });
    }
}

impl std::fmt::Debug for ToolContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ToolContext")
            .field("session_id", &self.session_id)
            .field("tool_call_id", &self.tool_call_id)
            .field("session_mode", &self.session_mode)
            .finish_non_exhaustive()
    }
}

/// Type-map for injecting custom data into the tool context.
#[derive(Clone, Default)]
pub struct Extensions {
    data: Arc<dashmap::DashMap<std::any::TypeId, Arc<dyn std::any::Any + Send + Sync>>>,
}

impl Extensions {
    pub fn insert<T: Send + Sync + 'static>(&self, val: T) {
        self.data.insert(std::any::TypeId::of::<T>(), Arc::new(val));
    }

    pub fn remove<T: Send + Sync + 'static>(&self) {
        self.data.remove(&std::any::TypeId::of::<T>());
    }

    pub fn extend(&self, other: &Self) {
        for entry in other.data.iter() {
            self.data.insert(*entry.key(), Arc::clone(entry.value()));
        }
    }

    /// Copies the current entries into an invocation-local type map.
    #[must_use]
    pub fn fork(&self) -> Self {
        let fork = Self::default();
        fork.extend(self);
        fork
    }

    #[must_use]
    pub fn get<T: Send + Sync + 'static>(&self) -> Option<Arc<T>> {
        self.data
            .get(&std::any::TypeId::of::<T>())
            .and_then(|v| Arc::clone(v.value()).downcast::<T>().ok())
    }
}
