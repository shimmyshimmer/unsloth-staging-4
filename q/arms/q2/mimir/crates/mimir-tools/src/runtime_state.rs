// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::file_context::{FileContextRecord, FileContextSource};

use crate::runtime_observation::{MAX_RUNTIME_OBSERVATIONS, RuntimeObservation};
use crate::{ask_user, file_access, file_context, status_update};
const WORKSPACE_TEXT_LIMIT: usize = 512;
const WORKSPACE_TOOL_NAME_LIMIT: usize = 160;

const WORKSPACE_MUTATION_PATH_LIMIT: usize = 16;
const WORKSPACE_TRUNCATION_MARKER: &str = " ... [truncated] ... ";

// ─── Runtime state ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default)]
pub struct ShellState {
    pub cwd: Option<PathBuf>,
    pub env_vars: HashMap<String, String>,
    pub removed_env_vars: HashSet<String>,
}

/// Owned state shared by tools in one agent runtime.
#[derive(Clone, Default)]
pub struct ToolRuntimeState {
    pub(crate) web: Arc<crate::web::WebState>,
    status_update: Arc<parking_lot::Mutex<Option<status_update::StatusSnapshot>>>,
    shell_state: Arc<parking_lot::Mutex<ShellState>>,

    shell_execution_sequence: Arc<AtomicU64>,
    shell_state_sequence: Arc<AtomicU64>,
    pub(crate) retained_terminals: Arc<crate::retained_terminal::RetainedTerminalStore>,
    user_requests: ask_user::UserRequests,
    request_origin: RequestOrigin,
    question_epoch: Arc<AtomicU64>,
    file_access: file_access::FileAccess,
    file_context: file_context::FileContextStore,
    runtime_observations: Arc<parking_lot::Mutex<RuntimeObservations>>,
    workspace: Arc<parking_lot::Mutex<mimir_types::WorkspaceRuntimeState>>,
}

fn trim_workspace_facts<T>(facts: &mut Vec<T>) {
    let overflow = facts.len().saturating_sub(mimir_types::MAX_WORKSPACE_FACTS);
    if overflow > 0 {
        facts.drain(..overflow);
    }
}

#[derive(Default)]
struct RuntimeObservations {
    sequence: u64,
    values: Vec<RuntimeObservation>,
}

/// The agent this runtime's user requests come from.
#[derive(Clone, Default)]
enum RequestOrigin {
    #[default]
    Main,
    Child {
        handle: String,
        attempt: Arc<dyn Fn() -> u32 + Send + Sync>,
    },
}

/// Runtime access for a retained process's background work. It never keeps the
/// retained-terminal store alive, so dropping the last owner still runs the
/// store's retirement instead of forming a cycle through the supervisor.
#[derive(Clone)]
pub(crate) struct WeakToolRuntimeState {
    retained_terminals: std::sync::Weak<crate::retained_terminal::RetainedTerminalStore>,
    /// Every other field; its own store is an unused empty placeholder.
    rest: ToolRuntimeState,
}

impl WeakToolRuntimeState {
    pub(crate) fn upgrade(&self) -> Option<ToolRuntimeState> {
        Some(ToolRuntimeState {
            retained_terminals: self.retained_terminals.upgrade()?,
            ..self.rest.clone()
        })
    }
}

impl ToolRuntimeState {
    /// Creates empty tool runtime state.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn downgrade(&self) -> WeakToolRuntimeState {
        WeakToolRuntimeState {
            retained_terminals: Arc::downgrade(&self.retained_terminals),
            rest: Self {
                retained_terminals: Arc::default(),
                ..self.clone()
            },
        }
    }

    /// Shares another runtime's file access, so reads and writes exclude each
    /// other across a parent and its children.
    #[must_use]
    pub fn with_file_access(mut self, file_access: file_access::FileAccess) -> Self {
        self.file_access = file_access;
        self
    }

    /// Publishes this child's user requests on its session's `requests`, tagged
    /// with its handle and the attempt `attempt` reports when each is asked.
    #[must_use]
    pub fn with_child_requests(
        mut self,
        requests: ask_user::UserRequests,
        handle: String,
        attempt: Arc<dyn Fn() -> u32 + Send + Sync>,
    ) -> Self {
        self.user_requests = requests;
        self.request_origin = RequestOrigin::Child { handle, attempt };
        self
    }

    /// Returns the file access shared by this runtime's agent tree.
    #[must_use]
    pub fn file_access(&self) -> &file_access::FileAccess {
        &self.file_access
    }

    /// Returns the current monotonic workspace revision.
    #[must_use]
    pub fn workspace_revision(&self) -> u64 {
        self.workspace.lock().revision
    }

    /// Returns the persistable deterministic workspace facts.
    #[must_use]
    pub fn workspace_runtime_state(&self) -> mimir_types::WorkspaceRuntimeState {
        self.workspace.lock().clone()
    }

    /// Replaces deterministic workspace facts from a persisted session projection.
    pub fn restore_workspace_runtime_state(&self, state: mimir_types::WorkspaceRuntimeState) {
        *self.workspace.lock() = state;
    }

    /// Records one declared workspace mutation and returns its resulting revision.
    pub fn record_workspace_mutation(
        &self,
        tool_name: impl Into<String>,
        paths: impl IntoIterator<Item = String>,
    ) -> u64 {
        let paths = paths
            .into_iter()
            .filter(|path| !path.is_empty())
            .map(|path| {
                mimir_types::text::truncate_middle_with_marker(
                    &path,
                    WORKSPACE_TEXT_LIMIT,
                    WORKSPACE_TRUNCATION_MARKER,
                )
            })
            .take(WORKSPACE_MUTATION_PATH_LIMIT)
            .collect::<Vec<_>>();
        if paths.is_empty() {
            return self.workspace_revision();
        }
        let mut workspace = self.workspace.lock();
        workspace.revision = workspace.revision.saturating_add(1);
        let revision = workspace.revision;
        let tool_name = mimir_types::text::truncate_middle_with_marker(
            &tool_name.into(),
            WORKSPACE_TOOL_NAME_LIMIT,
            WORKSPACE_TRUNCATION_MARKER,
        );
        workspace.mutations.push(mimir_types::WorkspaceMutation {
            revision,
            tool_name,
            paths,
        });
        trim_workspace_facts(&mut workspace.mutations);
        revision
    }

    /// Records a validation outcome at the current workspace revision.
    pub fn record_validation(&self, command: impl Into<String>, succeeded: bool) {
        let command = mimir_types::text::truncate_middle_with_marker(
            &command.into(),
            WORKSPACE_TEXT_LIMIT,
            WORKSPACE_TRUNCATION_MARKER,
        );
        let mut workspace = self.workspace.lock();
        let revision = workspace.revision;
        workspace.validations.push(mimir_types::ValidationOutcome {
            revision,
            command,
            succeeded,
        });
        trim_workspace_facts(&mut workspace.validations);
    }

    /// Records a bounded runtime observation for later prompt awareness.
    /// The observation is tagged with the current workspace revision.
    pub fn record_runtime_observation(&self, mut observation: RuntimeObservation) {
        observation.workspace_revision = self.workspace_revision();
        observation.normalize();
        let shell_session_id = observation.shell_session_id;
        let mut observations = self.runtime_observations.lock();
        if let Some(shell_session_id) = shell_session_id {
            observations
                .values
                .retain(|existing| existing.shell_session_id != Some(shell_session_id));
        }

        observations.sequence = observations.sequence.saturating_add(1);
        observation.sequence = observations.sequence;
        observations.values.push(observation);
        let overflow = observations
            .values
            .len()
            .saturating_sub(MAX_RUNTIME_OBSERVATIONS);
        if overflow > 0 {
            observations.values.drain(..overflow);
        }
    }

    /// Returns recent runtime observations.
    #[must_use]
    pub fn runtime_observations(&self, limit: usize) -> Vec<RuntimeObservation> {
        if limit == 0 {
            return Vec::new();
        }
        let observations = self.runtime_observations.lock();
        let start = observations.values.len().saturating_sub(limit);
        observations.values[start..].to_vec()
    }

    /// Returns the highest assigned runtime observation sequence.
    #[must_use]
    pub fn latest_runtime_observation_sequence(&self) -> Option<u64> {
        let sequence = self.runtime_observations.lock().sequence;
        (sequence > 0).then_some(sequence)
    }

    /// Clears runtime observations through an included checkpoint sequence.
    pub fn clear_runtime_observations_through(&self, sequence: u64) {
        self.runtime_observations
            .lock()
            .values
            .retain(|observation| observation.sequence > sequence);
    }

    /// Clears prompt-only runtime observations.
    pub fn clear_runtime_observations(&self) {
        let mut observations = self.runtime_observations.lock();
        observations.values.clear();
        observations.sequence = 0;
    }

    /// Asks the user these questions.
    pub fn begin_ask_user(
        &self,
        questions: Vec<ask_user::AskUserQuestion>,
    ) -> ask_user::AskUserWait {
        self.begin_user_request(questions, None)
    }

    /// Asks the user to approve the host's exact proposed action.
    pub fn begin_tool_approval(
        &self,
        questions: Vec<ask_user::AskUserQuestion>,
        approval: ask_user::ToolApprovalDetails,
    ) -> ask_user::AskUserWait {
        self.begin_user_request(questions, Some(approval))
    }

    fn begin_user_request(
        &self,
        questions: Vec<ask_user::AskUserQuestion>,
        approval: Option<ask_user::ToolApprovalDetails>,
    ) -> ask_user::AskUserWait {
        let source = match &self.request_origin {
            RequestOrigin::Main => ask_user::SessionAgent::Main,
            RequestOrigin::Child { handle, attempt } => ask_user::SessionAgent::Child {
                handle: handle.clone(),
                attempt: attempt(),
            },
        };
        self.question_epoch.fetch_add(1, Ordering::SeqCst);
        self.user_requests.begin(source, questions, approval)
    }

    /// Whether this runtime is a subagent's; its retained processes end when
    /// its attempt does.
    pub(crate) const fn is_child(&self) -> bool {
        matches!(self.request_origin, RequestOrigin::Child { .. })
    }

    /// The session's pending user requests, shared with its whole agent tree.
    #[must_use]
    pub fn user_requests(&self) -> &ask_user::UserRequests {
        &self.user_requests
    }

    /// Whether this runtime's own agent is waiting on the user.
    #[must_use]
    pub fn has_pending_user_request(&self) -> bool {
        self.user_requests
            .any_from(|source| match (&self.request_origin, source) {
                (RequestOrigin::Main, ask_user::SessionAgent::Main) => true,
                (
                    RequestOrigin::Child { handle, .. },
                    ask_user::SessionAgent::Child { handle: asked, .. },
                ) => handle == asked,
                _ => false,
            })
    }

    /// Counts the requests this runtime's agent has asked.
    #[must_use]
    pub fn question_epoch(&self) -> u64 {
        self.question_epoch.load(Ordering::SeqCst)
    }

    /// Replaces the status snapshot.
    pub fn set_status_update(&self, snapshot: status_update::StatusSnapshot) {
        *self.status_update.lock() = Some(snapshot);
    }

    /// Returns the status snapshot.
    #[must_use]
    pub fn get_status_update(&self) -> Option<status_update::StatusSnapshot> {
        self.status_update.lock().clone()
    }

    /// Clears the status snapshot.
    pub fn clear_status_update(&self) {
        *self.status_update.lock() = None;
    }

    /// Records the latest file content that was visible to or written by tools.
    pub fn record_file_context(&self, path: &Path, content: &str, source: FileContextSource) {
        self.file_context.record_content(path, content, source);
    }

    /// Marks an in-flight file write as Mimir-owned for watcher reconciliation.
    #[must_use]
    pub fn begin_mimir_file_write(&self, path: &Path) -> file_context::MimirFileWriteGuard {
        self.file_context.begin_mimir_write(path)
    }

    /// How this agent's last observation of `path` compares with content
    /// whose fingerprint is `content_fingerprint`.
    pub(crate) fn observed_file_content(
        &self,
        path: &Path,
        content_fingerprint: &str,
    ) -> file_context::ObservedContent {
        self.file_context.observed(path, content_fingerprint)
    }

    /// Records the latest file context from a precomputed fingerprint.
    pub fn record_file_context_fingerprint(
        &self,
        path: &Path,
        content_fingerprint: String,
        source: FileContextSource,
    ) {
        self.file_context
            .record_fingerprint(path, content_fingerprint, source, false);
    }

    /// Rebuilds tracked file context for a session from persisted records.
    pub fn restore_file_contexts(&self, records: impl IntoIterator<Item = FileContextRecord>) {
        self.file_context.restore(records);
    }

    /// Detects tracked files whose on-disk content changed since last observation.
    pub fn refresh_file_context_staleness(&self) -> Vec<PathBuf> {
        self.file_context.refresh_stale_files()
    }

    /// Returns latest tracked file context records for snapshotting.
    #[must_use]
    pub fn file_context_snapshot(&self) -> Vec<FileContextRecord> {
        self.file_context.snapshot()
    }

    /// Drains newly observed file context records for persistence.
    #[must_use]
    pub fn drain_file_context_records(&self) -> Vec<FileContextRecord> {
        self.file_context.drain_pending()
    }

    /// Requeues file context records that could not be persisted.
    pub fn requeue_file_context_records(&self, records: Vec<FileContextRecord>) {
        self.file_context.requeue_pending_front(records);
    }

    /// Returns tracked files whose on-disk content no longer matches tool context.
    #[must_use]
    pub fn stale_file_context_paths(&self) -> Vec<PathBuf> {
        self.file_context.stale_paths()
    }

    /// Returns shell state for this runtime.
    #[must_use]
    pub fn shell_state(&self) -> Arc<parking_lot::Mutex<ShellState>> {
        Arc::clone(&self.shell_state)
    }

    /// Starts one shell execution with a deterministic state-update sequence.
    #[must_use]
    pub fn begin_shell_execution(&self) -> (u64, ShellState) {
        let sequence = self
            .shell_execution_sequence
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        (sequence, self.shell_state.lock().clone())
    }

    /// Applies a completed shell state unless a later-launched command already won.
    pub fn persist_shell_state_if_latest(&self, sequence: u64, state: ShellState) -> bool {
        let mut shell_state = self.shell_state.lock();
        if self.shell_state_sequence.load(Ordering::Acquire) > sequence {
            return false;
        }
        self.shell_state_sequence.store(sequence, Ordering::Release);
        *shell_state = state;
        true
    }

    /// Returns a shell state snapshot.
    #[must_use]
    pub fn shell_state_snapshot(&self) -> ShellState {
        self.shell_state.lock().clone()
    }

    /// Clears shell state and terminates any remaining processes. Supervisors
    /// still running are stopped; use [`Self::settle_shell`] to await them.
    pub fn clear_shell_state(&self) {
        drop(self.reset_shell_state());
    }

    /// Terminates retained processes, clears shell state and awaits every
    /// launch's supervisor, so nothing a launch owns outlives settlement.
    pub async fn settle_shell(&self) {
        self.terminate_shell_processes().await;
        for supervisor in self.reset_shell_state() {
            // Stopped supervisors end at their next await point.
            let _ = supervisor.await;
        }
    }

    fn reset_shell_state(&self) -> Vec<tokio::task::JoinHandle<()>> {
        let mut shell_state = self.shell_state.lock();
        // The clear takes a sequence of its own: every command launched before
        // it is older, so a late completion can no longer persist its state.
        let fence = self
            .shell_execution_sequence
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1);
        self.shell_state_sequence.store(fence, Ordering::Release);
        *shell_state = ShellState::default();
        drop(shell_state);
        self.clear_retained_terminals()
    }
}
pub(crate) fn unix_time_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| {
            u64::try_from(duration.as_millis()).unwrap_or(u64::MAX)
        })
}
