// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Session ownership and control supplied by the application runtime.

use std::sync::Arc;

use async_trait::async_trait;
use mimir_runtime::ServiceKey;

pub use crate::carrier::bindings::mimir::sessions::session_control::{
    AcceptedAnswer, Answer, ApprovalDetails, ChildAttemptRef, ChildControl, ChildEnd, ChildHeader,
    ChildInfo, ChildOutcome, CommandResult, Compaction, CompactionBasis, CompactionMeasurement,
    CompactionTrigger, Completion, Configuration, ConfigurationChange, ContextRevision,
    ContextSelection, ContextSnapshot, ControlSource, Delivery, DisplayEntry, DisplayItem,
    EntryAnchor, EntryHeader, EntryPage, EntrySelection, ExecutionPreparation,
    ExecutionPreparationPhase, FilePage, FollowUpKind, GoalAction, GoalAdmission, GoalCause,
    GoalChange, GoalControls, GoalCriterion, GoalEvent, GoalEventKind, GoalGuidance, GoalInfo,
    GoalPhase, GoalTerms, Input, JournalCut, JournalRef, McpRemote, McpServer, McpStdio,
    McpTransport, Mode, ModelChoice, Notice, PageEntry, PendingFollowUp, PendingUserRequest,
    PlanArtifact, PlanDecision, PlanLifecycle, PlanStatus, PluginSnapshot, ProjectFile,
    ProviderChoice, Question, QuestionOption, Quiescence, ReasoningControl, RequestInfo,
    RequestStatus, Retirement, SessionAgent, SessionError, SessionInfo, SessionPage,
    SkillDescription, SnapshotEmphasis, SnapshotSpan, SnapshotTone, SubagentCompletion,
    SubagentDescription, SummaryDefault, SummaryTarget, TerminalInfo, TerminalStatus,
    TerminationReason, TodoItem, TodoList, TodoStatus, UserRequest, ViewActivity, ViewActivityItem,
    ViewCheckpoint, ViewChild, ViewDetail, ViewEvent, ViewItem, ViewObservation, ViewStart,
    ViewState,
};
pub use crate::input_types::{
    FileSelection, Image, ReferenceKind, SkillSelection, SubagentSelection, TextRange,
};

pub const SESSION_CONTROL_SERVICE: ServiceKey<SessionControlService> =
    ServiceKey::new("mimir.session-control");

/// An independent transient MCP grant. Drop starts cleanup; close awaits it.
#[async_trait]
pub trait PluginMcpAttachment: Send + Sync {
    async fn close(&self) -> Result<(), SessionError>;
}

/// One reader of a session's public view. Items keep coming until the session
/// closes; a reader that falls behind receives a reset rather than a gap.
#[async_trait]
pub trait SessionView: Send {
    /// The next item, or `None` once the session has closed.
    async fn next(&mut self) -> Option<ViewEvent>;
}

/// Access to one live session incarnation, either owning or ambient.
/// Only dropping the last owning attachment retires its runtime resources.
#[async_trait]
pub trait PluginSession: Send + Sync {
    /// Inventory usable by this live controller; never probes provider health.
    async fn models(&self) -> Result<Vec<ProviderChoice>, SessionError>;
    async fn files(
        &self,
        query: String,
        max_results: u32,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<FilePage, SessionError>;
    /// Rediscover without replacing provider owners or changing a running request.
    async fn refresh_models(&self) -> Result<Vec<ProviderChoice>, SessionError>;
    /// Native admission epoch and comprehensive idle eligibility.
    ///
    /// # Errors
    /// Returns an error when the session is closed or its native state is unavailable.
    fn quiescence(&self) -> Result<Quiescence, SessionError>;
    /// Conditional owning-attachment retirement; failed cleanup remains retry-owned.
    ///
    /// # Errors
    /// Returns an error when awaited retirement cleanup fails or the attachment is closed.
    async fn close_if_quiescent(&self, epoch: u64) -> Result<Retirement, SessionError>;
    /// List the session's host-resolved human commands, omitting those that
    /// need the native terminal UI.
    ///
    /// # Errors
    /// Returns an error if the session has retired or its command registry is unavailable.
    fn commands(&self) -> Result<Vec<crate::human_commands::Descriptor>, SessionError>;
    /// Pin execution to the controller, not this owning attachment. A pending
    /// callback must not keep last-owner close from cancelling and draining it.
    fn command(
        &self,
        name: String,
        tail: String,
        cancel: tokio_util::sync::CancellationToken,
    ) -> futures::future::BoxFuture<'static, Result<CommandResult, SessionError>>;
    /// Pins tools and execution state without starting a model turn.
    async fn tools(
        self: Arc<Self>,
        call: crate::ToolCallContext,
    ) -> Result<crate::ToolInvocation, String>;

    /// Atomically connect and own transient MCP servers, retaining this session.
    /// Cancellation returns None only after rollback succeeds. The caller must
    /// retain and join this operation through cancellation to observe cleanup errors.
    async fn attach_mcp(
        self: Arc<Self>,
        servers: Vec<McpServer>,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<Option<Arc<dyn PluginMcpAttachment>>, SessionError>;
    /// Release this attachment and await any retirement it starts, including
    /// the release of the session's cross-process execution lease.
    async fn release(self: Arc<Self>) -> Result<(), String>;
    /// Capture state, the saved root cut and the live cursor together.
    ///
    /// # Errors
    /// Returns an error if the session has retired.
    fn open_view(&self, detail: ViewDetail) -> Result<Box<dyn SessionView>, SessionError>;
    /// The state views deliver, read once.
    async fn state(&self) -> Result<ViewState, SessionError>;
    /// The proposed action, only while its exact approval is pending.
    fn approval_details(
        &self,
        user_request_id: &str,
    ) -> Result<Option<ApprovalDetails>, SessionError>;
    /// Read a bounded page of an immutable journal cut.
    async fn read_entries(&self, selection: EntrySelection) -> Result<EntryPage, SessionError>;
    /// Produce one public row encoding. The caller owns cancellation and awaits completion.
    async fn public_entry(
        &self,
        cut: JournalCut,
        id: String,
        output: tokio::sync::mpsc::Sender<String>,
        cancel: tokio_util::sync::CancellationToken,
    ) -> Result<(), SessionError>;
    /// Read a bounded committed model conversation without mutating it.
    async fn context_snapshot(
        &self,
        selection: ContextSelection,
    ) -> Result<ContextSnapshot, SessionError>;
    /// The effective skill catalog, without loading skill bodies.
    ///
    /// # Errors
    /// Returns an error if the session has retired.
    fn skills(&self) -> Result<Vec<SkillDescription>, SessionError>;
    /// Effective launchable native profiles. Reading these never starts a child.
    ///
    /// # Errors
    /// Returns an error if the session has retired.
    fn subagents(&self) -> Result<Vec<SubagentDescription>, SessionError>;
    /// Read the request saved with this key anywhere in the journal, without admission.
    async fn submitted_request(
        &self,
        submission_key: String,
    ) -> Result<Option<String>, SessionError>;
    /// Admit a prompt. A saved submission key returns its original request.
    async fn prompt(
        &self,
        input: Input,
        delivery: Delivery,
        submission_key: Option<String>,
    ) -> Result<String, SessionError>;
    async fn steer_prompt(
        &self,
        input: Input,
        submission_key: Option<String>,
    ) -> Result<String, SessionError>;
    fn pending_follow_ups(&self) -> Result<Vec<PendingFollowUp>, SessionError>;
    /// Add guidance to the active model run.
    ///
    /// # Errors
    /// Returns an error when no run can accept guidance.
    fn steer(&self, text: String) -> Result<(), SessionError>;
    /// Queue `plugin`'s coalesced status notice for this session's model;
    /// the transcript attributes it to `plugin_name`.
    ///
    /// # Errors
    /// Returns an error when the notice exceeds its limits or the session retired.
    fn notify(&self, plugin: &str, plugin_name: &str, notice: Notice) -> Result<(), SessionError>;
    async fn configure(&self, change: ConfigurationChange) -> Result<Configuration, SessionError>;
    async fn decide_plan(
        &self,
        plan_id: String,
        fingerprint: String,
        status: PlanStatus,
        decision: PlanDecision,
    ) -> Result<Option<String>, SessionError>;
    /// Change the session's goal as `/goal` does; start and resume return the
    /// accepted request id.
    async fn change_goal(
        &self,
        revision: String,
        change: GoalChange,
    ) -> Result<Option<String>, SessionError>;
    /// Answer one pending request by its host-assigned identity.
    ///
    /// # Errors
    /// Returns an error if the request expired or the answer is invalid.
    fn answer(&self, user_request_id: &str, answers: Vec<Answer>) -> Result<(), SessionError>;
    async fn withdraw(&self, id: &str) -> Result<bool, SessionError>;
    async fn cancel_request(&self, id: &str) -> Result<bool, SessionError>;
    fn cancel_all(&self);
    /// The session's native children; never claims a completion.
    async fn children(&self) -> Result<Vec<ChildInfo>, SessionError>;
    /// Exactly this attempt's outcome once it is terminal, read without
    /// claiming it. A continuation never replaces an earlier attempt's outcome.
    ///
    /// # Errors
    /// Returns an error if the session retired or the child or attempt is unknown.
    fn child_outcome(
        &self,
        handle: &str,
        attempt: u32,
    ) -> Result<Option<ChildOutcome>, SessionError>;
    /// Queue guidance for exactly one attempt.
    ///
    /// # Errors
    /// Returns an error if the session retired, the child is unknown or the text is empty.
    fn steer_child(
        &self,
        handle: &str,
        attempt: u32,
        text: String,
        source: ControlSource,
    ) -> Result<ChildControl, SessionError>;
    /// Request cancellation of exactly one attempt.
    ///
    /// # Errors
    /// Returns an error if the session retired or the child is unknown.
    fn stop_child(
        &self,
        handle: &str,
        attempt: u32,
        source: ControlSource,
    ) -> Result<ChildControl, SessionError>;
    /// Retained background terminals of this session's own model.
    fn terminals(&self) -> Result<Vec<TerminalInfo>, SessionError>;
    /// Recent output of one launch without consuming the model's unread output.
    fn terminal_tail(
        &self,
        launch_id: &str,
        max_bytes: u32,
    ) -> Result<Option<String>, SessionError>;
    /// Stop one running launch; false when it had already ended.
    async fn stop_terminal(&self, launch_id: &str) -> Result<bool, SessionError>;
}

/// Shared session creation and restoration. Implementations reuse one live
/// controller per session identity, including sessions attached by a frontend.
#[async_trait]
pub trait SessionControl: Send + Sync {
    /// Seal all hosted session admission and await session/lease cleanup.
    /// Idle-only refuses any busy/opening/retiring incarnation without cancellation.
    /// Does not retire the calling process frontend or runtime activation root.
    async fn drain(&self, idle_only: bool) -> Result<Vec<String>, SessionError>;
    /// Live-only access; implementations must not acquire an owning attachment.
    ///
    /// # Errors
    /// Returns an error if the requested incarnation is unavailable, not ready,
    /// or retiring.
    fn current(&self, id: &str) -> Result<Arc<dyn PluginSession>, SessionError>;
    /// Selectable choices under `cwd`'s effective settings and nonpersisting trust.
    /// An explicit trust overrides saved path/ancestor policy.
    async fn catalog(
        &self,
        cwd: String,
        project_trust: Option<bool>,
    ) -> Result<Vec<ProviderChoice>, SessionError>;
    async fn list(
        &self,
        cwd: Option<String>,
        cursor: Option<String>,
    ) -> Result<SessionPage, SessionError>;
    async fn create(
        &self,
        cwd: String,
        configuration: ConfigurationChange,
        project_trust: Option<bool>,
    ) -> Result<Arc<dyn PluginSession>, SessionError> {
        self.create_with_summary(cwd, configuration, project_trust, SummaryDefault::Inherit)
            .await
    }
    async fn create_with_summary(
        &self,
        cwd: String,
        configuration: ConfigurationChange,
        project_trust: Option<bool>,
        summary: SummaryDefault,
    ) -> Result<Arc<dyn PluginSession>, SessionError>;
    /// Reuse a live controller only with matching effective trust.
    async fn open(
        &self,
        id: String,
        project_trust: Option<bool>,
    ) -> Result<Arc<dyn PluginSession>, SessionError> {
        self.open_with_summary(id, project_trust, SummaryDefault::Inherit)
            .await
    }
    async fn open_with_summary(
        &self,
        id: String,
        project_trust: Option<bool>,
        summary: SummaryDefault,
    ) -> Result<Arc<dyn PluginSession>, SessionError>;
    /// Delete a saved session that no process has open.
    async fn delete(&self, id: String) -> Result<(), SessionError>;
}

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

#[derive(Clone)]
pub struct SessionControlService(pub Arc<dyn SessionControl>);

/// The shared public transcript allowlist, compiled against each carrier's WIT types.
pub mod public_rows {
    use crate::carrier::bindings::mimir::{
        agent::agent_types as agent, presentation::types as presentation,
        sessions::session_control as api,
    };
    use crate::json_types as json;
    include!("../../mimir-plugin-sdk/src/public_rows.rs");
}
