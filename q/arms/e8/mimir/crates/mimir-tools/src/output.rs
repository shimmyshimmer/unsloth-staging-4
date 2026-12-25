// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Maximum aggregate bytes retained for complete before/after file contents.
pub const MAX_FILE_CHANGE_CONTENT_BYTES: usize = 64 * 1024;

// ─── Tool result ─────────────────────────────────────────────────────────────

/// Recoverable anchors preserved in structured retrieval metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrievalAnchor {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u64>,
}

/// Structured summary of a retrieval result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RetrievalProfile {
    pub subject: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shown: Option<u64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub anchors: Vec<RetrievalAnchor>,
}

/// Structured summary of file changes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FileChangeProfile {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub files: Vec<FileChangeFile>,
}

impl FileChangeProfile {
    /// Creates a profile for one changed file.
    #[must_use]
    pub fn single(file: FileChangeFile) -> Self {
        Self { files: vec![file] }
    }
}

/// Structured summary of one changed file.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent serialized flags of a wire record; each defaults separately"
)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChangeFile {
    pub path: String,
    pub status: FileChangeStatus,
    /// Supplied total counts. None means unavailable, never zero.
    pub additions: Option<u64>,
    pub deletions: Option<u64>,
    #[serde(default)]
    pub binary: bool,
    /// The producer supplied only a partial record of the change.
    #[serde(default)]
    pub partial: bool,
    /// The producer clipped retained diff content.
    #[serde(default)]
    pub truncated: bool,
    /// No textual diff is available (independently of counts).
    #[serde(default)]
    pub unavailable: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub replacements: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub complete: Option<FileChangeContents>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub hunks: Vec<FileChangeHunk>,
}

impl FileChangeFile {
    /// Builds a file-change summary from old and new text.
    ///
    /// Complete contents are retained only when their aggregate size is within
    /// [`MAX_FILE_CHANGE_CONTENT_BYTES`] and they agree with `status`.
    #[must_use]
    pub fn from_text_diff(
        path: impl Into<String>,
        status: FileChangeStatus,
        old: &str,
        new: &str,
        replacements: Option<u64>,
        context_lines: usize,
    ) -> Self {
        let complete = FileChangeContents::bounded(status, old, new);
        let hunks = crate::tool_primitives::diff::hunked_line_diff(old, new, context_lines)
            .into_iter()
            .map(|lines| FileChangeHunk {
                lines: lines.into_iter().map(FileChangeLine::from).collect(),
            })
            .collect::<Vec<_>>();
        let additions = hunks
            .iter()
            .flat_map(|hunk| &hunk.lines)
            .filter(|line| line.kind == FileChangeLineKind::Added)
            .count();
        let deletions = hunks
            .iter()
            .flat_map(|hunk| &hunk.lines)
            .filter(|line| line.kind == FileChangeLineKind::Removed)
            .count();
        Self {
            path: path.into(),
            status,
            additions: Some(u64::try_from(additions).unwrap_or(u64::MAX)),
            deletions: Some(u64::try_from(deletions).unwrap_or(u64::MAX)),
            binary: false,
            partial: false,
            truncated: false,
            unavailable: false,
            replacements,
            complete,
            hunks,
        }
    }
}

/// Final state of a changed file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileChangeStatus {
    Created,
    Updated,
    Deleted,
}

/// Bounded complete contents for one file operation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChangeContents {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub old_text: Option<String>,
    pub new_text: String,
}

impl FileChangeContents {
    fn bounded(status: FileChangeStatus, old: &str, new: &str) -> Option<Self> {
        if old.len().saturating_add(new.len()) > MAX_FILE_CHANGE_CONTENT_BYTES {
            return None;
        }
        let old_text = match status {
            FileChangeStatus::Created if old.is_empty() => None,
            FileChangeStatus::Updated => Some(old.to_string()),
            FileChangeStatus::Deleted if new.is_empty() => Some(old.to_string()),
            FileChangeStatus::Created | FileChangeStatus::Deleted => return None,
        };
        Some(Self {
            old_text,
            new_text: new.to_string(),
        })
    }
}

/// Structured hunk in a file change.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FileChangeHunk {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lines: Vec<FileChangeLine>,
}

/// One line in a file-change hunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChangeLine {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub old_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_line: Option<u64>,
    pub kind: FileChangeLineKind,
    pub content: String,
}

impl From<crate::tool_primitives::diff::DiffLine> for FileChangeLine {
    fn from(line: crate::tool_primitives::diff::DiffLine) -> Self {
        let kind = match line.tag {
            crate::tool_primitives::diff::ChangeTag::Added => FileChangeLineKind::Added,
            crate::tool_primitives::diff::ChangeTag::Removed => FileChangeLineKind::Removed,
            crate::tool_primitives::diff::ChangeTag::Unchanged => FileChangeLineKind::Context,
        };

        Self {
            old_line: line.old_line_u64(),
            new_line: line.new_line_u64(),
            kind,
            content: line.content,
        }
    }
}

/// Kind of line in a file-change hunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FileChangeLineKind {
    Context,
    Added,
    Removed,
}

/// Why a retained-terminal shell call stopped waiting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShellWaitOutcome {
    Yielded,
    WaitExpired,
    ProcessExited,
    Cancelled,
}

impl ShellWaitOutcome {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Yielded => "yielded",
            Self::WaitExpired => "wait_expired",
            Self::ProcessExited => "process_exited",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "yielded" => Some(Self::Yielded),
            "wait_expired" => Some(Self::WaitExpired),
            "process_exited" => Some(Self::ProcessExited),
            "cancelled" => Some(Self::Cancelled),
            _ => None,
        }
    }
}

/// Typed execution facts emitted by the shell tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct ShellExecutionMetadata {
    pub command: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(default)]
    pub timed_out: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_timeout_seconds: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub new_cwd: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session_id: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub launch_id: Option<uuid::Uuid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_empty: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<crate::RetainedTerminalStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wait_outcome: Option<ShellWaitOutcome>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_yield_time_ms: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effective_yield_time_ms: Option<u64>,
}

impl ShellExecutionMetadata {
    pub const DETAILS_KEY: &'static str = "shell_execution";

    /// Reads typed shell facts from the shell tool's raw metadata.
    #[must_use]
    pub fn from_metadata(metadata: &Value) -> Option<Self> {
        Some(Self {
            command: metadata.get("command")?.as_str()?.to_string(),
            exit_code: metadata
                .get("exitCode")
                .and_then(Value::as_i64)
                .and_then(|value| i32::try_from(value).ok()),
            timed_out: metadata
                .get("timedOut")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            requested_timeout_seconds: metadata
                .get("requestedTimeoutSeconds")
                .and_then(Value::as_u64),
            cwd: metadata
                .get("cwd")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            new_cwd: metadata
                .get("newCwd")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            duration_ms: metadata.get("duration_ms").and_then(Value::as_u64),
            session_id: metadata
                .get("sessionId")
                .and_then(Value::as_u64)
                .and_then(|value| u32::try_from(value).ok()),
            launch_id: metadata
                .get("launchId")
                .and_then(Value::as_str)
                .and_then(|id| id.parse().ok()),
            output_empty: metadata.get("outputEmpty").and_then(Value::as_bool),
            status: metadata
                .get("status")
                .and_then(Value::as_str)
                .and_then(crate::RetainedTerminalStatus::from_str),
            wait_outcome: metadata
                .get("waitOutcome")
                .and_then(Value::as_str)
                .and_then(ShellWaitOutcome::parse),
            requested_yield_time_ms: metadata.get("requestedYieldTimeMs").and_then(Value::as_u64),
            effective_yield_time_ms: metadata.get("effectiveYieldTimeMs").and_then(Value::as_u64),
        })
    }

    /// Reads typed shell facts persisted in tool-result details.
    #[must_use]
    pub fn from_details(details: &Value) -> Option<Self> {
        serde_json::from_value(details.get(Self::DETAILS_KEY)?.clone()).ok()
    }

    /// Writes typed shell facts into tool-result details.
    pub fn write_to_details(&self, details: &mut Value) {
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        if let Some(map) = details.as_object_mut()
            && let Ok(value) = serde_json::to_value(self)
        {
            map.insert(Self::DETAILS_KEY.to_string(), value);
        }
    }
}

/// Typed output profile for a tool result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "profile", rename_all = "snake_case")]
pub enum ToolOutputProfile {
    #[default]
    Generic,
    FileRead(FileReadProfile),
    FileChange(FileChangeProfile),
    Retrieval(RetrievalProfile),
}

/// Structured metadata for one `read_file` result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileReadProfile {
    pub files: Vec<FileReadEntry>,
    pub content_fingerprint: String,
}

/// Structured metadata for one file in a `read_file` result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileReadEntry {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub end_line: Option<u64>,
    pub total_lines: u64,
    pub lines_returned: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_start_line: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub requested_end_line: Option<u64>,
    pub content_fingerprint: String,
}

impl ToolOutputProfile {
    pub const DETAILS_KEY: &'static str = "output_profile";

    /// Reads a profile previously stored in tool-result details.
    #[must_use]
    pub fn from_details(details: &Value) -> Option<Self> {
        serde_json::from_value(details.get(Self::DETAILS_KEY)?.clone()).ok()
    }

    /// Writes this profile into a details object.
    pub fn write_to_details(&self, details: &mut Value) {
        if !details.is_object() {
            *details = serde_json::json!({});
        }
        if let Some(map) = details.as_object_mut()
            && let Ok(profile) = serde_json::to_value(self)
        {
            map.insert(Self::DETAILS_KEY.to_string(), profile);
        }
    }

    /// Stable label for diagnostics.
    #[must_use]
    pub const fn diagnostic_kind(&self) -> &'static str {
        match self {
            Self::Generic => "generic",
            Self::FileRead(_) => "file_read",
            Self::FileChange(_) => "file_change",
            Self::Retrieval(_) => "retrieval",
        }
    }
}
