// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Dev-only strict HTTP/SSE and WebSocket transport recording and replay.
//!
//! Recording is an explicit operation that forwards live traffic and writes a
//! scrubbed candidate only after successful finalization. Replay is read-only,
//! credential-free, strict, and has no upstream fallback.

mod cassette;
mod server;

use std::io;

pub use cassette::{NormalizationRule, TransportOptions};
pub use server::{RecordingServer, ReplayServer};

/// Transport recorder/replayer error.
#[derive(Debug, thiserror::Error)]
pub enum TransportError {
    /// Invalid API configuration.
    #[error("transport configuration error: {0}")]
    Configuration(String),
    /// Invalid or incompatible cassette data.
    #[error("cassette error: {0}")]
    Cassette(String),
    /// Strict matching, consumption, or task-settlement failure.
    #[error("transport verification failed: {0}")]
    Verification(String),
    /// Unsafe or unsupported bytes would otherwise enter a recording.
    #[error("unsafe recording refused: {0}")]
    UnsafeRecording(String),
    /// Wire protocol failure.
    #[error("transport protocol error: {0}")]
    Protocol(String),
    /// Upstream HTTP failure.
    #[error("upstream request failed: {0}")]
    Upstream(#[source] reqwest::Error),
    /// Body compression or decompression failure.
    #[error("body codec failed: {0}")]
    Decode(#[source] io::Error),
    /// Cassette JSON failure.
    #[error("cassette serialization failed: {0}")]
    Serialize(#[source] serde_json::Error),
    /// Filesystem or listener failure.
    #[error("transport I/O failed: {0}")]
    Io(#[source] io::Error),
    /// Server task failed to settle.
    #[error("transport task failed: {0}")]
    Join(#[source] tokio::task::JoinError),
}

/// Recorder/replayer result.
pub type Result<T> = std::result::Result<T, TransportError>;
