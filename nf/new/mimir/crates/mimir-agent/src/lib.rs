// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! mimir-agent: The high-level agent loop, builder, and streaming runtime.

mod branch_summary;
mod builder;
mod cache_affinity;

mod model_runtime;

pub mod context_analyzer;
mod context_snapshot;
pub use context_snapshot::{
    ContextSelection, MAX_CONTEXT_BYTES, MAX_CONTEXT_MESSAGES, SelectedContext,
    select_context_messages,
};
pub mod contract;
mod conversation;
pub mod events;

pub mod execution;
pub mod interception;
pub mod observations;

pub mod goal;

mod history_compression;
pub use history_compression::HistoryCompressionOutcome;
mod images;
mod output;
mod plan_guidance;

pub mod profiles;
mod run_input;
mod runner;

mod summary_runtime;
pub mod turn_mode;

#[doc(inline)]
pub use execution::{
    ExecutionBudgetSource, ExecutionController, ExecutionSnapshot, ExecutionSummary,
    ExecutionTerminalCause, ExecutionWindow,
};
pub use mimir_types::{
    AcceptedPlanContext, PlanArtifactIdentity, PromptCommandSubagentCompletion, PromptIntent,
    SubagentRunStatus, TaskIntent,
};
pub use output::{AgentOutput, FinishedTool};

pub use interception::{
    AgentInterception, GuestInterceptionIdentity, InterceptionFailure, InterceptionOwner,
    InterceptionPlacement, InterceptionRegistration, ModelRequestOutcome,
    ModelResponseStreamInvocation, ModelResponseStreamNext, ModelStreamError, ToolExecution,
    ToolExecutionError, ToolExecutionNext, ToolPostExecution, ToolPostExecutionFailure,
    ToolPreExecution, ToolPreExecutionFailure, ToolPreExecutionOutcome, TurnInput,
    TurnInputOutcome, TurnStopping, TurnStoppingDecision, TurnStoppingOutcome,
};

pub use observations::{
    NativeDeliveryRegistration, NativeSessionDelivery, ObservationDiagnostic, ObservationOwner,
    ObservationRegistration, SessionEventEmitter, SessionObservation, SessionObservationBroker,
    SessionObservationSource,
};

pub use run_input::{
    DelegationCatalog, DelegationContextSnapshot, LineRange, ParseLineRangeError, RunImage,
    RunInput, RunReference, RunReferenceKind, RunSkill, RunSubagentMention,
};
pub use runner::tool_output::{
    ArtifactCleanupOutcome, OutputReduction, OutputReductionKind, RawOutputArtifact,
    RestoredToolDisplay, RestoredToolDisplaySource, RetainedFileChange, RetainedShellFacts,
    RetainedSourceRead, ToolDisplayAvailability, ToolDisplayProjection, ToolFailureFacts,
    ToolOutputProjection, ToolRetentionFacts,
};

pub use runner::ToolInvocationBroker;

use mimir_memory::{
    JsonlSessionStore, SessionAppendItem, SessionAppendOutcome, SessionAppendParent,
    SessionLeafTarget, SessionPlanLifecycle, SessionProjectionSnapshot, SessionPromptCommand,
    UsageJournal, UsageRecord, UsageSource,
};
use mimir_tools::status_update::StatusItem;
use mimir_types::{Message, MimirError, Usage};
use std::collections::HashMap;

use std::future::Future;

use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
#[derive(Debug)]
pub(crate) struct CompletionFailure {
    pub(crate) error: MimirError,
    pub(crate) usage: Option<Usage>,
}

#[expect(
    clippy::needless_pass_by_value,
    reason = "the error adapter consumes the failed operation outcome and is used at owned error conversion boundaries"
)]
fn inference_and_journal_error(original: &MimirError, journal: MimirError) -> MimirError {
    MimirError::Other(anyhow::anyhow!(
        "{original}; additionally failed to persist the usage fact: {journal}"
    ))
}

#[derive(Clone)]
pub(crate) struct UsageRecorder {
    journal: Option<Arc<UsageJournal>>,
    root_session_id: String,
    session_id: String,
}

impl UsageRecorder {
    pub(crate) fn new(
        journal: Option<Arc<UsageJournal>>,
        root_session_id: String,
        session_id: String,
    ) -> Self {
        Self {
            journal,
            root_session_id,
            session_id,
        }
    }
    pub(crate) async fn record(
        &self,
        source: UsageSource,
        provider: &str,
        model: &str,
        usage: &Usage,
    ) -> mimir_types::Result<()> {
        let Some(journal) = &self.journal else {
            return Ok(());
        };
        journal
            .append(&UsageRecord::new(
                chrono::Utc::now(),
                &self.root_session_id,
                &self.session_id,
                provider,
                model,
                source,
                usage.clone(),
            ))
            .await
    }

    pub(crate) async fn finalize<T>(
        &self,
        source: UsageSource,
        provider: &str,
        model: &str,
        attempt: std::result::Result<T, CompletionFailure>,
        completed_usage: impl FnOnce(&T) -> &Usage,
    ) -> mimir_types::Result<T> {
        match attempt {
            Ok(value) => {
                self.record(source, provider, model, completed_usage(&value))
                    .await?;
                Ok(value)
            }
            Err(failure) => {
                if let Some(usage) = &failure.usage
                    && let Err(journal) = self.record(source, provider, model, usage).await
                {
                    return Err(inference_and_journal_error(&failure.error, journal));
                }
                Err(failure.error)
            }
        }
    }
}

// Re-exports
pub use builder::AgentBuilder;
pub use conversation::persisted_usage_from_messages;
pub use mimir_types::{ContextTokenBreakdown, SessionMode};

pub use events::{
    AgentStream, AgentStreamControl, ContextEvent, HistoryCheckpointEvent, HistoryCheckpointPhase,
    LifecycleEvent, PlanEvent, RunEvent, SessionEvent, StreamEvent, ToolEvent, TreeEvent,
    TreeNavigationOutcome, TurnEvent, UsageEvent, WarningState,
};

/// Semantic target for tree navigation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeNavigationTarget {
    /// Navigate to the exact manually selected tree entry.
    Selection(String),
    /// Rewind the active run owning this currently durable entry.
    ActiveRun(String),
}

/// Tree navigation request for a session transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeNavigationRequest {
    pub target: TreeNavigationTarget,
    pub from: Option<SessionLeafTarget>,
    pub summary: TreeSummaryMode,
}

/// How tree navigation should handle the branch being left.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TreeSummaryMode {
    None,
    Summarize { custom_instructions: Option<String> },
}

/// Recovers crash-left artifact tombstones for canonical session children.
///
/// # Errors
///
/// Returns an error when contained scanning, locking, validation, or removal fails.
pub fn recover_pending_artifact_deletions(
    artifact_sessions_dir: impl AsRef<std::path::Path>,
    transcript_dir: impl AsRef<std::path::Path>,
) -> std::io::Result<usize> {
    runner::tool_output::recover_pending_artifact_deletions(
        artifact_sessions_dir.as_ref(),
        transcript_dir.as_ref(),
    )
}

// ─── Agent ───────────────────────────────────────────────────────────────────

/// Bounded cleanup status returned by [`Agent::shutdown_for_host`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostCleanupStatus {
    Completed,
    TimedOut,
    Failed(String),
}

/// Structured result of host-initiated agent shutdown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostShutdownOutcome {
    /// Whether an active run was present and received a cancellation request.
    pub active_run_cancel_requested: bool,
    /// Outcome of shell-process and transient-runtime cleanup.
    pub cleanup: HostCleanupStatus,
}

impl HostShutdownOutcome {
    /// Returns whether all cleanup completed within the requested bound.
    #[must_use]
    pub const fn cleanup_completed(&self) -> bool {
        matches!(self.cleanup, HostCleanupStatus::Completed)
    }
}

pub struct Agent {
    model_runtime: model_runtime::ModelRuntime,

    _model_registrations: Vec<mimir_provider::catalog::ProviderRegistration>,
    tools: mimir_tools::ToolCatalogView,

    prompt_context: mimir_tools::prompt_context::PromptContextRegistry,
    model: ModelSettings,
    prompts: PromptSettings,
    runtime: Arc<RuntimeSettings>,
    integrations: AgentIntegrations,
    interception: AgentInterception,

    observations: observations::ObservationPublisher,

    conversation: ConversationState,
}

struct ModelSettings {
    model: Option<String>,
    max_tokens: u32,
    temperature: Option<f32>,
    reasoning: parking_lot::Mutex<ReasoningSettings>,
    openai: mimir_provider::OpenAiProviderOptions,
}

#[derive(Clone, Copy, Default)]
struct ReasoningSettings {
    thinking_budget: Option<u32>,
    effort: Option<mimir_provider::registry::ReasoningEffort>,
}

#[derive(Default)]
struct PromptSettings {
    role_prompt: Option<String>,
}

#[derive(Debug, Clone)]
struct ArtifactFilesystem {
    root: mimir_memory::contained_fs::ContainedDir,
    /// Size and time of change of the saved outputs whose hash was right.
    /// Every request names them, and reading each file again took longer the
    /// more a run had saved.
    checked: Arc<parking_lot::Mutex<HashMap<PathBuf, (u64, std::time::SystemTime)>>>,
}

impl ArtifactFilesystem {
    fn new(root: mimir_memory::contained_fs::ContainedDir) -> Self {
        Self {
            root,
            checked: Arc::default(),
        }
    }
}

/// Session-owned tool state and output storage, shared by model and plugin calls.
pub struct ToolExecutionRuntime {
    cancellation: tokio_util::sync::CancellationToken,
    calls: Arc<tokio::sync::RwLock<()>>,
    activity_epoch: std::sync::atomic::AtomicU64,
    active_calls: std::sync::atomic::AtomicUsize,
    mode: parking_lot::Mutex<Option<SessionMode>>,
    session_id: String,
    memory: Option<Arc<JsonlSessionStore>>,
    working_dir: PathBuf,
    is_git_worktree: bool,
    tool_output_artifact_dir: Option<PathBuf>,
    artifact_filesystem: Option<ArtifactFilesystem>,
    #[cfg(test)]
    artifact_fault_once: std::sync::atomic::AtomicU8,
    #[cfg(test)]
    before_call_admission_once: parking_lot::Mutex<Option<Box<dyn FnOnce() + Send>>>,
    tool_runtime: mimir_tools::ToolRuntimeState,
    artifact_lifecycle: tokio::sync::Mutex<()>,
    in_flight_artifacts:
        parking_lot::Mutex<HashMap<PathBuf, runner::tool_output::InFlightArtifact>>,
}

struct ToolCallGuard<'a> {
    _guard: tokio::sync::RwLockReadGuard<'a, ()>,
    active: &'a std::sync::atomic::AtomicUsize,
}
impl Drop for ToolCallGuard<'_> {
    fn drop(&mut self) {
        self.active
            .fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
    }
}

impl ToolExecutionRuntime {
    /// Creates tool execution state without requiring a model provider.
    ///
    /// # Errors
    ///
    /// Returns an error when the configured artifact directory cannot be opened safely.
    pub fn new(
        working_dir: PathBuf,
        session_id: &str,
        artifact_dir: Option<PathBuf>,
        memory: Option<Arc<JsonlSessionStore>>,
    ) -> mimir_types::Result<Self> {
        let artifact_filesystem = artifact_dir
            .as_ref()
            .map(|path| runner::tool_output::open_artifact_filesystem(path, session_id))
            .transpose()?;
        Ok(Self {
            cancellation: tokio_util::sync::CancellationToken::new(),
            calls: Arc::new(tokio::sync::RwLock::new(())),
            activity_epoch: std::sync::atomic::AtomicU64::new(0),
            active_calls: std::sync::atomic::AtomicUsize::new(0),
            mode: parking_lot::Mutex::new(None),
            session_id: session_id.to_string(),
            memory,
            is_git_worktree: mimir_tools::tool_primitives::git::is_git_worktree(&working_dir),
            working_dir,
            tool_output_artifact_dir: artifact_dir,
            artifact_filesystem,
            #[cfg(test)]
            artifact_fault_once: std::sync::atomic::AtomicU8::new(0),
            #[cfg(test)]
            before_call_admission_once: parking_lot::Mutex::new(None),
            tool_runtime: mimir_tools::ToolRuntimeState::new(),
            artifact_lifecycle: tokio::sync::Mutex::new(()),
            in_flight_artifacts: parking_lot::Mutex::new(HashMap::new()),
        })
    }

    /// The latest coarse mode recorded by this runtime.
    #[must_use]
    pub fn recorded_mode(&self) -> Option<SessionMode> {
        *self.mode.lock()
    }

    /// Creates a call context using the owning conversation's mutable tool state.
    #[must_use]
    pub fn context(
        &self,
        cancel_token: tokio_util::sync::CancellationToken,
        extensions: mimir_tools::Extensions,
    ) -> mimir_tools::ToolContext {
        mimir_tools::ToolContext {
            working_dir: self.working_dir.clone(),
            session_id: self.session_id.clone(),
            cancel_token,
            tool_call_id: None,
            invocation_id: None,
            invocation_deadline: None,
            session_mode: SessionMode::Build,
            tool_runtime: self.tool_runtime.clone(),
            extensions,
        }
    }

    /// Inspects native tool calls, questions, and retained process work without
    /// closing admission or cancelling work.
    #[must_use]
    pub fn is_quiescent(&self) -> bool {
        self.active_calls.load(std::sync::atomic::Ordering::SeqCst) == 0
            && !self.cancellation.is_cancelled()
            && !self.tool_runtime.has_pending_user_request()
            && !self.tool_runtime.has_unsettled_shell()
    }

    #[must_use]
    pub fn activity_epoch(&self) -> u64 {
        self.activity_epoch
            .load(std::sync::atomic::Ordering::SeqCst)
            .saturating_add(self.tool_runtime.question_epoch())
    }

    /// Closes tool admission only if all admitted calls have finished.
    ///
    /// Hold the owned guard across configuration changes; dropping it reopens
    /// admission. This never cancels work or waits for active calls to finish.
    /// Session shutdown must be awaited after releasing the guard.
    ///
    /// # Errors
    ///
    /// Returns an error while calls, questions, or retained process work are active,
    /// another guard is held, or the session is retiring.
    pub fn try_configuration_guard(
        &self,
    ) -> Result<tokio::sync::OwnedRwLockWriteGuard<()>, String> {
        let guard = Arc::clone(&self.calls).try_write_owned().map_err(|_| {
            "Tool calls must finish before changing configuration, and configuration changes cannot overlap"
                .to_string()
        })?;
        if self.cancellation.is_cancelled() {
            return Err("tool session is retiring".to_string());
        }
        if self.tool_runtime.has_pending_user_request() || self.tool_runtime.has_unsettled_shell() {
            return Err("tool session has unanswered questions or retained process work".into());
        }
        Ok(guard)
    }

    fn try_call_guard(&self) -> Result<ToolCallGuard<'_>, String> {
        #[cfg(test)]
        {
            let before_admission = self.before_call_admission_once.lock().take();
            if let Some(before_admission) = before_admission {
                before_admission();
            }
        }
        let guard = self.calls.try_read().map_err(|_| {
            "Tool admission is closed while session configuration changes or retires".to_string()
        })?;
        // Check permanent closure under the same fence retirement takes. An
        // escaped caller can outlive cleanup; its own token need not be cancelled.
        if self.cancellation.is_cancelled() {
            return Err("tool session is retiring".to_string());
        }
        self.active_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.activity_epoch
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Ok(ToolCallGuard {
            _guard: guard,
            active: &self.active_calls,
        })
    }

    /// Permanently closes admission. Await shutdown to confirm cleanup.
    pub fn close_admission(&self) {
        self.cancellation.cancel();
    }

    pub async fn shutdown(&self) {
        self.close_admission();
        self.settle().await;
    }

    /// Await admitted tool calls and release their unpersisted artifacts without
    /// retiring this session. Retained processes are settled separately: the
    /// launching request's cancelled settlement stops them; otherwise a yielded
    /// session belongs to the conversation until its own lifetime expires, it is
    /// terminated, or the session shuts down.
    /// A timeout leaves ownership with the caller; it is not completed cleanup.
    pub async fn settle_request(&self, timeout: std::time::Duration) -> bool {
        tokio::time::timeout(timeout, async {
            let _calls = self.calls.write().await;
            runner::tool_output::release_session_artifact_publications(self).await;
        })
        .await
        .is_ok()
    }

    async fn settle(&self) {
        let _calls = self.calls.write().await;
        runner::tool_output::release_session_artifact_publications(self).await;
        self.tool_runtime.settle_shell().await;
        self.tool_runtime.clear_runtime_observations();
    }

    #[must_use]
    pub fn state(&self) -> mimir_tools::ToolRuntimeState {
        self.tool_runtime.clone()
    }
}

impl Drop for ToolExecutionRuntime {
    fn drop(&mut self) {
        self.tool_runtime.clear_shell_state();
        self.tool_runtime.clear_runtime_observations();
    }
}

struct RuntimeSettings {
    tools: Arc<ToolExecutionRuntime>,

    tool_extensions: mimir_tools::Extensions,

    image_cache:
        parking_lot::Mutex<HashMap<crate::images::ImageCacheKey, crate::images::PreparedImage>>,
    history_compression: history_compression::HistoryProcessor,
    summary: Arc<summary_runtime::SummaryRuntime>,
    cancel_token: tokio_util::sync::CancellationToken,
    active_run_cancel: Arc<parking_lot::Mutex<Option<tokio_util::sync::CancellationToken>>>,
    active_run_idle: tokio::sync::Notify,
    active_run_tasks: parking_lot::Mutex<Vec<tokio::task::JoinHandle<()>>>,
    latest_plan_lifecycle: parking_lot::Mutex<Option<SessionPlanLifecycle>>,

    boundary_input_source: Option<Arc<dyn Fn() -> Vec<RunInput> + Send + Sync>>,
}

struct AgentIntegrations {
    memory: Option<Arc<JsonlSessionStore>>,
    usage_journal: Option<Arc<UsageJournal>>,
}

struct ConversationState {
    session_id: Option<String>,

    root_session_id: String,
    cache_scope_id: String,
    messages: Arc<parking_lot::Mutex<Vec<Message>>>,
    cumulative_usage: Arc<parking_lot::Mutex<Usage>>,
    auxiliary_usage: Arc<parking_lot::Mutex<Usage>>,
}

struct StreamObservationRegistration {
    registration: ObservationRegistration,
    terminal: tokio::sync::oneshot::Receiver<()>,
    close_guard: StreamCloseGuard,
}

struct StreamCloseGuard(Arc<std::sync::Mutex<Option<mpsc::UnboundedSender<SessionEvent>>>>);

impl Drop for StreamCloseGuard {
    fn drop(&mut self) {
        self.0.lock().expect("frontend stream sender lock").take();
    }
}

impl Agent {
    /// Whether this generation's coding and summary execution snapshots are
    /// current. Hosts check only at refresh/retry/next-request boundaries; an
    /// admitted run or summary call keeps its pin through metadata-only updates.
    #[must_use]
    pub fn execution_models_are_current(&self) -> bool {
        self.model_runtime.primary_is_current() && self.runtime.summary.is_current()
    }

    fn first_appended_entry_id(outcome: SessionAppendOutcome) -> mimir_types::Result<String> {
        outcome
            .entry_ids
            .into_iter()
            .next()
            .ok_or_else(|| MimirError::Config("Session append did not write an entry".to_string()))
    }

    ///
    /// # Errors
    ///
    /// Returns an error if pending goal transitions cannot be persisted.
    pub async fn flush_goal_changes(&self) -> mimir_types::Result<()> {
        let Some(task) = self
            .runtime
            .tool_extensions
            .get::<mimir_types::GoalContext>()
        else {
            return Ok(());
        };
        let Some(memory) = &self.integrations.memory else {
            if let Some(last_revision) = task
                .controller
                .pending_changes()
                .last()
                .map(|change| change.goal.revision)
            {
                task.controller.acknowledge_through(last_revision);
            }
            return Ok(());
        };
        memory
            .append_goal_changes(self.session_id(), &task)
            .await
            .map_err(MimirError::from)?;
        Ok(())
    }

    #[must_use]
    pub fn builder() -> AgentBuilder {
        AgentBuilder::default()
    }

    fn session_id(&self) -> &str {
        self.conversation
            .session_id
            .as_deref()
            .expect("agent session id is assigned during build")
    }

    fn model_selection(
        &self,
        model: &str,
    ) -> mimir_types::Result<mimir_provider::catalog::CatalogModel> {
        self.model_runtime.resolve(model)
    }

    fn window(&self) -> context_analyzer::ContextWindow {
        self.model_runtime
            .window(self.model.model.as_deref().unwrap_or_default())
    }

    fn model_context_window(&self, model: &str) -> u64 {
        self.model_runtime.context_window(model)
    }

    fn model_capabilities(&self, model: &str) -> mimir_provider::ProviderCapabilities {
        self.model_runtime.capabilities(model)
    }

    fn model_provider_id(&self, model: &str) -> mimir_types::Result<String> {
        self.model_selection(model)
            .or_else(|_| {
                self.model
                    .model
                    .as_deref()
                    .ok_or_else(|| MimirError::Provider("no model is configured".to_string()))
                    .and_then(|primary| self.model_selection(primary))
            })
            .map(|selection| selection.provider_id)
    }

    async fn provider_call_context(
        &self,
        operation_id: String,
        deadline: Option<tokio::time::Instant>,
        cancellation: tokio_util::sync::CancellationToken,
    ) -> mimir_provider::catalog::InvocationContext {
        let session_id = self.session_id().to_string();
        let conversation_revision = match &self.integrations.memory {
            Some(memory) => memory
                .session_revision(&session_id)
                .await
                .ok()
                .map(|revision| revision.generation),
            None => None,
        };
        mimir_provider::catalog::InvocationContext {
            workspace: self.runtime.tools.working_dir.clone(),
            workspace_id: self.runtime.tools.working_dir.display().to_string(),
            session_id: Some(session_id),
            conversation_revision,
            operation_id,
            deadline,
            cancellation,
        }
    }

    fn cache_scope_id(&self) -> &str {
        &self.conversation.cache_scope_id
    }

    /// Return the current session access mode.
    #[must_use]
    pub fn mode(&self) -> SessionMode {
        self.recorded_mode().unwrap_or_default()
    }

    /// Captures the live prompt and skill generations visible to this agent.
    #[must_use]
    pub fn prompt_context_snapshot(&self) -> mimir_tools::prompt_context::PromptContextSnapshot {
        self.prompt_context.snapshot()
    }

    /// Updates reasoning for subsequent requests without replacing conversation state.
    pub fn set_reasoning(
        &self,
        effort: Option<mimir_provider::registry::ReasoningEffort>,
        thinking_budget: Option<u32>,
    ) {
        *self.model.reasoning.lock() = ReasoningSettings {
            thinking_budget,
            effort,
        };
    }

    /// Set the current session access mode.
    pub fn set_mode(&self, mode: SessionMode) {
        self.remember_mode(mode);
    }

    fn recorded_mode(&self) -> Option<SessionMode> {
        self.runtime.tools.recorded_mode()
    }

    fn remember_mode(&self, mode: SessionMode) {
        *self.runtime.tools.mode.lock() = Some(mode);
    }

    fn clear_mode(&self) {
        *self.runtime.tools.mode.lock() = None;
    }

    /// Return the current `update_status` snapshot for this session.
    #[must_use]
    pub fn status_items(&self) -> Vec<StatusItem> {
        self.runtime
            .tools
            .tool_runtime
            .get_status_update()
            .map(|snapshot| snapshot.items)
            .unwrap_or_default()
    }

    /// Restore `update_status` state from persisted session messages.
    pub fn restore_status_state(&self, messages: &[Message]) {
        if let Some(snapshot) = mimir_tools::status_update::latest_status_from_messages(messages) {
            self.runtime.tools.tool_runtime.set_status_update(snapshot);
        } else {
            self.runtime.tools.tool_runtime.clear_status_update();
        }
    }

    /// Returns the agent's shared tool runtime state (its questions, approvals and
    /// background terminals) without borrowing an active run.
    #[must_use]
    pub fn tool_runtime_state(&self) -> mimir_tools::ToolRuntimeState {
        self.runtime.tools.tool_runtime.clone()
    }

    /// Toggle plan mode for this agent session.
    #[must_use]
    pub fn toggle_plan_mode(&self) -> SessionMode {
        let mode = match self.mode() {
            SessionMode::Build => SessionMode::Plan,
            SessionMode::Plan => SessionMode::Build,
        };
        self.set_mode(mode);
        mode
    }

    /// Run a prompt through the agentic loop.
    ///
    /// # Errors
    ///
    /// Returns an error when provider completion, tool execution, session persistence,
    /// or interception processing fails.
    pub async fn run(&self, input: RunInput) -> mimir_types::Result<AgentOutput> {
        runner::run_agent(self, input).await
    }

    /// Run with streaming — returns a stream of `SessionEvent`s.
    /// Takes `Arc<Self>` so the agent can safely outlive the caller in the spawned task.
    #[must_use]
    pub fn run_stream(self: &Arc<Self>, input: RunInput) -> AgentStream {
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        let event_emitter = self.event_emitter().new_activity();
        let StreamObservationRegistration {
            registration: observation,
            terminal,
            close_guard,
        } = self.observe_stream(&event_emitter.activity_id(), event_tx);
        let (control_tx, control_rx) = mpsc::channel(64);
        let (steering_tx, steering_rx) = mpsc::unbounded_channel();

        let steering_boundary = self
            .runtime
            .tool_extensions
            .get::<mimir_tools::BoundarySignal>()
            .map(|signal| signal.as_ref().clone());
        let cancellation = events::RunCancellation::default();

        let agent = Arc::clone(self);
        let runner_cancel = cancellation.clone();

        let task = tokio::spawn(Box::pin(async move {
            let result = Box::pin(runner::run_agent_streaming(
                &agent,
                input,
                event_emitter.clone(),
                control_rx,
                steering_rx,
                runner_cancel,
            ))
            .await;
            let event = match result {
                Ok(output) => SessionEvent::Run(events::RunEvent::Complete(Box::new(output))),
                Err(error) => SessionEvent::Run(events::RunEvent::Error {
                    message: error.to_string(),
                    diagnostic: mimir_types::FailureDiagnostic::from(&error),
                }),
            };
            event_emitter.emit(event);

            let _ = terminal.await;
            drop(close_guard);
        }));
        let mut tasks = self.runtime.active_run_tasks.lock();
        tasks.retain(|task| !task.is_finished());
        tasks.push(task);

        AgentStream::new(
            event_rx,
            control_tx,
            Some(steering_tx),
            Some(observation),
            steering_boundary,
            cancellation,
        )
    }

    /// Compresses completed session history immediately.
    ///
    /// # Errors
    ///
    /// Returns an error when the ordered session store is unavailable, persistence fails,
    /// or `cancel` is cancelled.
    pub async fn compress_history(
        &self,
        cancel: &CancellationToken,
    ) -> mimir_types::Result<HistoryCompressionOutcome> {
        self.compress_history_now(cancel).await
    }

    /// Navigate the active session tree.
    #[must_use]
    pub fn navigate_tree_stream(self: &Arc<Self>, request: TreeNavigationRequest) -> AgentStream {
        let (event_tx, event_rx) = mpsc::unbounded_channel();
        let event_emitter = self.event_emitter().new_activity();
        let StreamObservationRegistration {
            registration: observation,
            terminal,
            close_guard,
        } = self.observe_stream(&event_emitter.activity_id(), event_tx);
        let (control_tx, control_rx) = mpsc::channel(64);
        let cancellation = events::RunCancellation::default();

        let agent = Arc::clone(self);
        let runner_cancel = cancellation.graceful.clone();

        let task = tokio::spawn(async move {
            let result = runner::navigate_tree_streaming(
                &agent,
                event_emitter.clone(),
                control_rx,
                runner_cancel,
                request,
            )
            .await;
            let event = match result {
                Ok(outcome) => SessionEvent::Tree(events::TreeEvent::NavigationFinished(outcome)),
                Err(error) => SessionEvent::Tree(events::TreeEvent::NavigationFinished(
                    events::TreeNavigationOutcome::Failed(error.to_string()),
                )),
            };
            event_emitter.emit(event);

            let _ = terminal.await;
            drop(close_guard);
        });
        let mut tasks = self.runtime.active_run_tasks.lock();
        tasks.retain(|task| !task.is_finished());
        tasks.push(task);

        AgentStream::new(
            event_rx,
            control_tx,
            None,
            Some(observation),
            None,
            cancellation,
        )
    }

    /// Access the conversation history.
    #[must_use]
    pub fn messages(&self) -> Vec<Message> {
        self.conversation.messages.lock().clone()
    }

    /// Replace conversation history from a persisted session projection.
    pub fn restore_session_messages(&self, messages: &[Message]) {
        *self.conversation.messages.lock() = messages.to_vec();
        *self.conversation.cumulative_usage.lock() =
            conversation::persisted_usage_from_messages(messages);
        self.restore_status_state(messages);
    }

    /// Replace conversation history and lifetime usage from a persisted branch projection.
    pub fn restore_session_projection(&self, projection: &SessionProjectionSnapshot) {
        self.conversation
            .messages
            .lock()
            .clone_from(&projection.model_messages);
        *self.conversation.cumulative_usage.lock() = projection.usage.clone();
        self.restore_status_state(&projection.model_messages);
        self.restore_plan_lifecycle(projection);
        self.runtime
            .tools
            .tool_runtime
            .restore_workspace_runtime_state(projection.workspace_runtime_state.clone());
    }

    pub(crate) fn restore_plan_lifecycle(&self, projection: &SessionProjectionSnapshot) {
        *self.runtime.latest_plan_lifecycle.lock() = projection
            .plan_lifecycle
            .clone()
            .or_else(|| projection.latest_plan_lifecycle.clone());
    }

    /// Return the current persisted session tree target.
    ///
    /// # Errors
    ///
    /// Returns an error when this agent was built without an ordered session store.
    pub async fn active_session_leaf_target(&self) -> mimir_types::Result<SessionLeafTarget> {
        let (Some(memory), Some(session_id)) =
            (&self.integrations.memory, &self.conversation.session_id)
        else {
            return Err(MimirError::Config(
                "Active session leaf requires an ordered session store".to_string(),
            ));
        };
        memory.active_leaf_target(session_id).await
    }

    /// Append a prompt command lifecycle entry to the current session.
    ///
    /// # Errors
    ///
    /// Returns an error when this agent has no ordered session store or
    /// persistence fails.
    pub async fn append_prompt_command(
        &self,
        command: SessionPromptCommand,
    ) -> mimir_types::Result<String> {
        let (Some(memory), Some(session_id)) =
            (&self.integrations.memory, &self.conversation.session_id)
        else {
            return Err(MimirError::Config(
                "Prompt lifecycle requires an ordered session store".to_string(),
            ));
        };
        Self::first_appended_entry_id(
            memory
                .append_entries(
                    session_id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::PromptCommand(command)],
                )
                .await
                .map_err(MimirError::from)?,
        )
    }

    /// Append a plan lifecycle entry to the current session.
    ///
    /// # Errors
    ///
    /// Returns an error when this agent has no ordered session store or
    /// persistence fails.
    pub async fn append_plan_lifecycle(
        &self,
        lifecycle: SessionPlanLifecycle,
    ) -> mimir_types::Result<String> {
        let (Some(memory), Some(session_id)) =
            (&self.integrations.memory, &self.conversation.session_id)
        else {
            return Err(MimirError::Config(
                "Plan lifecycle requires an ordered session store".to_string(),
            ));
        };
        let entry_id = Self::first_appended_entry_id(
            memory
                .append_entries(
                    session_id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::PlanLifecycle(lifecycle.clone())],
                )
                .await
                .map_err(MimirError::from)?,
        )?;
        *self.runtime.latest_plan_lifecycle.lock() = Some(lifecycle);
        Ok(entry_id)
    }

    /// Append a caller-supplied message to the active conversation.
    ///
    /// # Errors
    ///
    /// Returns an error when the agent is running or persistence fails.
    pub async fn append_message(&self, message: Message) -> mimir_types::Result<()> {
        if self.runtime.active_run_cancel.lock().is_some() {
            return Err(MimirError::AlreadyRunning);
        }

        let should_load_history = self.conversation.messages.lock().is_empty();
        if should_load_history
            && let (Some(memory), Some(session_id)) =
                (&self.integrations.memory, &self.conversation.session_id)
        {
            let projection = memory
                .project_session(session_id, SessionLeafTarget::Default)
                .await?;
            self.restore_session_projection(&projection);
        }

        if let (Some(memory), Some(session_id)) =
            (&self.integrations.memory, &self.conversation.session_id)
        {
            let append_result = memory
                .append_entries(
                    session_id,
                    SessionAppendParent::Active,
                    &[SessionAppendItem::Message(message.clone())],
                )
                .await;
            match append_result {
                Ok(_) => {
                    runner::tool_output::mark_artifacts_durable(
                        self,
                        std::slice::from_ref(&message),
                    )
                    .await;
                    self.conversation.messages.lock().push(message);
                }
                Err(error) => {
                    if error.appended_entries > 0 {
                        runner::tool_output::mark_artifacts_durable(
                            self,
                            std::slice::from_ref(&message),
                        )
                        .await;
                        self.conversation.messages.lock().push(message);
                    } else {
                        runner::tool_output::release_unpersisted_artifacts(
                            self,
                            std::slice::from_ref(&message),
                        )
                        .await;
                    }

                    return Err(mimir_types::MimirError::from(error));
                }
            }
        } else {
            self.conversation.messages.lock().push(message);
        }

        Ok(())
    }
    /// Releases artifacts published for messages that were not persisted.
    pub async fn release_unpersisted_artifacts(&self, messages: &[Message]) {
        runner::tool_output::release_unpersisted_artifacts(self, messages).await;
    }

    /// Execute one tool as an explicit user action.
    ///
    /// # Errors
    ///
    /// Returns an error when another agent run is active.
    pub fn execute_tool_once(
        &self,
        tool_name: impl Into<String>,
        input: serde_json::Value,
    ) -> impl Future<Output = mimir_types::Result<FinishedTool>> + '_ {
        runner::execute_tool_once(self, tool_name.into(), input)
    }

    /// Get total token usage for this session, including auxiliary model calls.
    #[must_use]
    pub fn usage(&self) -> Usage {
        self.conversation.cumulative_usage.lock().clone()
    }

    pub(crate) fn record_usage(&self, usage: &Usage) {
        self.conversation.cumulative_usage.lock().merge(usage);
    }

    pub(crate) fn auxiliary_usage(&self) -> Usage {
        self.conversation.auxiliary_usage.lock().clone()
    }

    pub(crate) fn record_auxiliary_usage(&self, usage: &Usage) {
        self.conversation.auxiliary_usage.lock().merge(usage);
        self.record_usage(usage);
    }

    pub(crate) fn usage_recorder(&self) -> UsageRecorder {
        UsageRecorder::new(
            self.integrations.usage_journal.clone(),
            self.conversation.root_session_id.clone(),
            self.session_id().to_string(),
        )
    }

    pub(crate) async fn record_usage_fact(
        &self,
        source: UsageSource,
        provider: &str,
        model: &str,
        usage: &Usage,
    ) -> mimir_types::Result<()> {
        self.usage_recorder()
            .record(source, provider, model, usage)
            .await
    }

    /// Irreversibly withdraws this session's tool authority and cancels active work.
    ///
    /// This only closes admission. The owner must retain the Agent and await
    /// [`Self::shutdown_for_host`], retrying failed cleanup before releasing it.
    pub fn request_retirement(&self) {
        self.runtime.tools.cancellation.cancel();
        self.cancel();
    }

    /// Permanently closes tool admission, cancels active work, and settles the session.
    ///
    /// This Agent cannot be reused for tool execution after shutdown. Use
    /// [`Self::settle_for_host`] between attempts of a retained child conversation.
    pub async fn shutdown_for_host(&self, timeout: std::time::Duration) -> HostShutdownOutcome {
        self.request_retirement();
        self.settle_for_host(timeout).await
    }

    /// Settles an attempt without retiring its conversation's tool session.
    ///
    /// Joins active run tasks before draining tool calls and transient shell/artifact
    /// state. Each run's cancellation remains sticky; later runs get fresh lifetimes.
    /// Timed-out cleanup remains retryable and must complete before reusing the Agent.
    pub async fn settle_for_host(&self, timeout: std::time::Duration) -> HostShutdownOutcome {
        let started = std::time::Instant::now();
        let mut outcome = self.quiesce_for_host(timeout).await;
        if outcome.cleanup_completed()
            && tokio::time::timeout(
                timeout.saturating_sub(started.elapsed()),
                self.runtime.tools.settle(),
            )
            .await
            .is_err()
        {
            outcome.cleanup = HostCleanupStatus::TimedOut;
        }
        outcome
    }

    /// Retires model work while retaining session-owned tool state.
    pub async fn quiesce_for_host(&self, timeout: std::time::Duration) -> HostShutdownOutcome {
        let active_run_cancel_requested = self
            .runtime
            .active_run_cancel
            .lock()
            .as_ref()
            .is_some_and(|token| {
                token.cancel();
                true
            });
        let cleanup = async {
            let run_result = self.wait_for_active_run_tasks().await;
            self.wait_for_active_run_idle().await;
            self.runtime.history_compression.settle().await;
            run_result
        };
        let cleanup = match tokio::time::timeout(timeout, cleanup).await {
            Ok(Ok(())) => HostCleanupStatus::Completed,
            Ok(Err(error)) => HostCleanupStatus::Failed(error),
            Err(_) => HostCleanupStatus::TimedOut,
        };
        HostShutdownOutcome {
            active_run_cancel_requested,
            cleanup,
        }
    }

    async fn wait_for_active_run_tasks(&self) -> Result<(), String> {
        let mut failure = None;
        loop {
            let tasks = {
                let mut tracked = self.runtime.active_run_tasks.lock();
                if tracked.is_empty() {
                    return failure.map_or(Ok(()), Err);
                }
                (!tracked.iter().any(|task| !task.is_finished()))
                    .then(|| std::mem::take(&mut *tracked))
            };
            let Some(tasks) = tasks else {
                tokio::task::yield_now().await;
                continue;
            };
            for task in tasks {
                if let Err(error) = task.await
                    && failure.is_none()
                {
                    failure = Some(error.to_string());
                }
            }
        }
    }
    async fn wait_for_active_run_idle(&self) {
        loop {
            let idle = self.runtime.active_run_idle.notified();
            if self.runtime.active_run_cancel.lock().is_none() {
                return;
            }
            idle.await;
        }
    }

    /// Cancel a running agent.
    pub fn cancel(&self) {
        if let Some(token) = self.runtime.active_run_cancel.lock().as_ref() {
            token.cancel();
        }
    }

    /// Remove unreachable raw tool-output artifacts for this session.
    ///
    /// # Errors
    /// Returns an error when durable entries cannot be loaded or artifact I/O fails.
    pub async fn cleanup_tool_output_artifacts(
        &self,
    ) -> mimir_types::Result<ArtifactCleanupOutcome> {
        runner::tool_output::cleanup_artifacts(self).await
    }

    /// Delete the durable session, then its exact configured artifact subtree.
    ///
    /// # Errors
    /// Returns an error when transcript or artifact deletion fails.
    pub async fn delete_session(&self) -> mimir_types::Result<()> {
        runner::tool_output::delete_session(self).await
    }

    fn observe_stream(
        &self,
        activity_id: &str,
        sender: mpsc::UnboundedSender<SessionEvent>,
    ) -> StreamObservationRegistration {
        let agent_id = self.observations.agent_id().to_string();
        let activity_id = activity_id.to_string();
        let owner = ObservationOwner::native(format!("frontend-stream:{activity_id}"));
        let matching_agent = agent_id.clone();
        let sender = Arc::new(std::sync::Mutex::new(Some(sender)));
        let callback_sender = Arc::clone(&sender);
        let (terminal_sender, terminal) = tokio::sync::oneshot::channel();
        let terminal_sender = Arc::new(std::sync::Mutex::new(Some(terminal_sender)));
        let callback_terminal = Arc::clone(&terminal_sender);
        let registration = self.observations.broker().observe_matching(
            owner,
            move |source, _| source.agent_id == matching_agent && source.run_id == activity_id,
            move |observation| {
                let sender = Arc::clone(&callback_sender);
                let terminal_sender = Arc::clone(&callback_terminal);
                async move {
                    let terminal = matches!(
                        observation.event,
                        SessionEvent::Run(
                            events::RunEvent::Complete(_) | events::RunEvent::Error { .. }
                        ) | SessionEvent::Tree(events::TreeEvent::NavigationFinished(_))
                    );
                    let result = sender
                        .lock()
                        .expect("frontend stream sender lock")
                        .as_ref()
                        .ok_or_else(|| "frontend stream already closed".to_string())?
                        .send(observation.event)
                        .map_err(|_| {
                            "frontend stream closed during observation delivery".to_string()
                        });
                    if terminal {
                        sender.lock().expect("frontend stream sender lock").take();
                        if let Some(done) = terminal_sender
                            .lock()
                            .expect("frontend stream terminal lock")
                            .take()
                        {
                            let _ = done.send(());
                        }
                    }
                    result
                }
            },
        );
        StreamObservationRegistration {
            registration,
            terminal,
            close_guard: StreamCloseGuard(sender),
        }
    }

    /// Returns an agent-scoped ingress for tool and frontend adapter events.
    #[must_use]
    pub fn event_emitter(&self) -> SessionEventEmitter {
        SessionEventEmitter::new(self.observations.clone())
    }

    /// Returns the immutable observation source shared by this agent generation.
    #[must_use]
    pub fn observation_broker(&self) -> &SessionObservationBroker {
        self.observations.broker()
    }
}
