// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! A provider that is never expected to serve a completion.

use async_trait::async_trait;
use mimir_provider::{CompletionRequest, CompletionStream, Provider, ProviderCapabilities};
use mimir_types::{MimirError, Result};

/// Default context window advertised by [`NoopProvider`].
pub const DEFAULT_CONTEXT_WINDOW: u64 = 4096;

/// The message used when a [`NoopProvider`] is called but should not have been.
const NOOP_ERROR: &str = "noop provider should not run";

/// What a [`NoopProvider`] does if a test does call it.
#[derive(Clone, Copy, Debug, Default)]
enum OnCall {
    /// Return a provider error naming the accidental call.
    #[default]
    Error,
    /// Panic with the caller's message, for tests asserting the provider is unused.
    Unreachable(&'static str),
}

/// Minimal [`Provider`] for tests that need one but do not exercise it.
///
/// The default configuration advertises a 4096-token window and returns a
/// provider error if it is called. Tests that require the provider to be
/// provably unused use [`NoopProvider::unreachable`] so an accidental call
/// panics with a test-specific message instead.
#[derive(Clone, Copy, Debug)]
pub struct NoopProvider {
    context_window: u64,
    vision: bool,
    on_call: OnCall,
}

impl Default for NoopProvider {
    fn default() -> Self {
        Self {
            context_window: DEFAULT_CONTEXT_WINDOW,
            vision: false,
            on_call: OnCall::Error,
        }
    }
}

impl NoopProvider {
    /// Default no-op provider: a 4096-token window that errors if called.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// No-op provider that panics with `message` if a test calls it.
    #[must_use]
    pub fn unreachable(message: &'static str) -> Self {
        Self {
            on_call: OnCall::Unreachable(message),
            ..Self::default()
        }
    }

    /// Override the advertised context window.
    #[must_use]
    pub fn with_context_window(mut self, context_window: u64) -> Self {
        self.context_window = context_window;
        self
    }

    /// Advertise vision support.
    #[must_use]
    pub fn with_vision(mut self, vision: bool) -> Self {
        self.vision = vision;
        self
    }
}

#[async_trait]
impl Provider for NoopProvider {
    fn name(&self) -> &'static str {
        "noop"
    }

    fn context_window(&self, _model: &str) -> u64 {
        self.context_window
    }

    fn capabilities(&self, _model: &str) -> ProviderCapabilities {
        ProviderCapabilities {
            vision: self.vision,
            ..ProviderCapabilities::default()
        }
    }

    async fn complete(&self, _request: CompletionRequest) -> Result<CompletionStream> {
        match self.on_call {
            OnCall::Error => Err(MimirError::Provider(NOOP_ERROR.to_string())),
            OnCall::Unreachable(message) => unreachable!("{message}"),
        }
    }
}
