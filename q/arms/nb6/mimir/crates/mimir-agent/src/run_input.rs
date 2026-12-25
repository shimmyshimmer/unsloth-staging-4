// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{fmt, ops::Range, path::PathBuf, str::FromStr};

use mimir_memory::{PromptCommandImage, PromptCommandStatus, SessionPromptCommand};
use mimir_types::{
    AcceptedPlanContext, GoalContext, ImageDetail, ImageSource, PlanArtifactIdentity, PluginNotice,
    PromptCommandLineRange, PromptCommandReference, PromptCommandReferenceKind, PromptCommandSkill,
    PromptCommandSubagentCompletion, PromptCommandSubagentMention, PromptCommandTextRange,
    PromptIntent, SubagentRunPresentation, TaskIntent, UserSubagentAction,
};

const MAX_SESSION_WORKER_CONTEXT: usize = 8;

/// Input for one agent run.
#[derive(Debug, Clone, PartialEq)]
pub struct RunInput {
    visible_text: String,
    references: Vec<RunReference>,
    skills: Vec<RunSkill>,
    subagent_mentions: Vec<RunSubagentMention>,
    subagent_completions: Vec<PromptCommandSubagentCompletion>,
    plugin_notices: Vec<PluginNotice>,
    user_subagent_actions: Vec<UserSubagentAction>,
    session_workers: Vec<SubagentRunPresentation>,
    omitted_session_workers: usize,
    images: Vec<RunImage>,
    prompt_intent: PromptIntent,
    task_intent: TaskIntent,
    plan_markdown: Option<String>,
    subagent_role_context: Option<String>,
    prompt_command_id: Option<String>,
    submission_key: Option<String>,
    execution_window: Option<crate::ExecutionWindow>,
}

/// Request-local context that model-facing delegation tools may forward to a child.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegationContextSnapshot {
    pub current_request: String,
    pub references: Vec<RunReference>,
    pub skills: Vec<RunSkill>,
    pub task_intent: TaskIntent,
    pub plan_markdown: Option<String>,
    pub plan_artifact: Option<PlanArtifactIdentity>,
    pub issue_updates: Vec<String>,
    pub parent_mode: mimir_types::SessionMode,
}

/// The launchable subagent definitions and concurrency limit, supplied by the
/// host to an agent that can delegate. The agent renders it on each request
/// into the retained `delegation` runtime section, which is resent only when
/// it changes, so the `agent` tool's description and the tool array stay fixed
/// as definitions are added or reloaded.
#[derive(Clone)]
pub struct DelegationCatalog(std::sync::Arc<dyn Fn() -> String + Send + Sync>);

impl DelegationCatalog {
    pub fn new(render: impl Fn() -> String + Send + Sync + 'static) -> Self {
        Self(std::sync::Arc::new(render))
    }

    #[must_use]
    pub fn render(&self) -> String {
        (self.0)()
    }
}

/// A selected prompt reference resolved as model-only context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunReference {
    visible_text: String,
    path: PathBuf,
    kind: RunReferenceKind,
    line_range: Option<LineRange>,
}

/// A selected Agent Skill resolved as model-only context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunSkill {
    visible_text: String,
    name: String,
    path: Option<PathBuf>,
    text_range: Option<Range<usize>>,
}

/// A selected subagent resolved as model-only context.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunSubagentMention {
    visible_text: String,
    name: String,
    description: String,
    text_range: Option<Range<usize>>,
}

/// An image attachment selected in the prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunImage {
    placeholder: String,
    source: ImageSource,
}

/// The filesystem kind selected by a prompt reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RunReferenceKind {
    /// A regular file reference.
    File,
    /// A directory reference.
    Directory,
}

/// A one-based inclusive line range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LineRange {
    start: usize,
    end: usize,
}

/// Error returned when parsing a line range from prompt text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseLineRangeError;

const IMPLEMENT_ACCEPTED_PLAN_USER_TURN: &str = "Implement the suggested plan";
impl RunInput {
    /// Visible user text persisted when a saved plan is accepted.
    pub const ACCEPTED_PLAN_VISIBLE_TEXT: &'static str = IMPLEMENT_ACCEPTED_PLAN_USER_TURN;

    /// Creates run input from user-visible text.
    #[must_use]
    pub fn new(visible_text: impl Into<String>) -> Self {
        Self {
            visible_text: visible_text.into(),
            references: Vec::new(),
            skills: Vec::new(),
            subagent_mentions: Vec::new(),
            subagent_completions: Vec::new(),
            plugin_notices: Vec::new(),
            user_subagent_actions: Vec::new(),
            session_workers: Vec::new(),
            omitted_session_workers: 0,
            images: Vec::new(),
            prompt_intent: PromptIntent::Fresh,
            task_intent: TaskIntent::Task,
            plan_markdown: None,

            subagent_role_context: None,
            prompt_command_id: None,
            submission_key: None,
            execution_window: None,
        }
    }

    /// Adds one selected prompt reference to this run.
    #[must_use]
    pub fn with_reference(mut self, reference: RunReference) -> Self {
        self.references.push(reference);
        self
    }

    /// Adds selected prompt references to this run.
    #[must_use]
    pub fn with_references(mut self, references: impl IntoIterator<Item = RunReference>) -> Self {
        self.references.extend(references);
        self
    }

    /// Adds one selected Agent Skill to this run.
    #[must_use]
    pub fn with_skill(mut self, skill: RunSkill) -> Self {
        self.skills.push(skill);
        self
    }

    /// Adds selected Agent Skills to this run.
    #[must_use]
    pub fn with_skills(mut self, skills: impl IntoIterator<Item = RunSkill>) -> Self {
        self.skills.extend(skills);
        self
    }

    /// Adds one selected subagent mention to this run.
    #[must_use]
    pub fn with_subagent_mention(mut self, mention: RunSubagentMention) -> Self {
        self.subagent_mentions.push(mention);
        self
    }

    /// Adds selected subagent mentions to this run.
    #[must_use]
    pub fn with_subagent_mentions(
        mut self,
        mentions: impl IntoIterator<Item = RunSubagentMention>,
    ) -> Self {
        self.subagent_mentions.extend(mentions);
        self
    }

    /// Creates hidden boundary input carrying completed background subagents
    /// and plugin status notices; neither is user instruction.
    #[must_use]
    pub fn boundary_follow_up(
        completions: impl IntoIterator<Item = PromptCommandSubagentCompletion>,
        notices: impl IntoIterator<Item = PluginNotice>,
    ) -> Self {
        let mut input = Self::continue_task("");
        input.subagent_completions.extend(completions);
        input.plugin_notices.extend(notices);
        input
    }

    /// Adds the user's direct actions on subagents, which the parent reads as
    /// hidden boundary context.
    #[must_use]
    pub fn with_user_subagent_actions(
        mut self,
        actions: impl IntoIterator<Item = UserSubagentAction>,
    ) -> Self {
        self.user_subagent_actions.extend(actions);
        self
    }

    /// Sets the bounded point-in-time snapshot of session workers.
    #[must_use]
    pub fn with_session_workers(
        mut self,
        subagents: impl IntoIterator<Item = SubagentRunPresentation>,
    ) -> Self {
        self.session_workers.clear();
        let mut workers = subagents.into_iter().collect::<Vec<_>>();
        workers.sort_by_key(|worker| worker.status.is_terminal());
        self.omitted_session_workers = workers.len().saturating_sub(MAX_SESSION_WORKER_CONTEXT);
        self.session_workers
            .extend(workers.into_iter().take(MAX_SESSION_WORKER_CONTEXT));
        self
    }

    /// Adds one image attachment to this run.
    #[must_use]
    pub fn with_image(mut self, image: RunImage) -> Self {
        self.images.push(image);
        self
    }

    /// Adds image attachments to this run.
    #[must_use]
    pub fn with_images(mut self, images: impl IntoIterator<Item = RunImage>) -> Self {
        self.images.extend(images);
        self
    }

    /// Sets the prompt intent for this run.
    #[must_use]
    pub fn with_prompt_intent(mut self, intent: PromptIntent) -> Self {
        self.prompt_intent = intent;
        self
    }

    /// Sets the task intent for this run.
    #[must_use]
    pub fn with_task_intent(mut self, intent: TaskIntent) -> Self {
        self.task_intent = intent;
        self
    }

    /// Adds the plan markdown used for request-local plan guidance.
    #[must_use]
    pub fn with_plan_markdown(mut self, markdown: impl Into<String>) -> Self {
        self.plan_markdown = Some(markdown.into());
        self
    }

    /// Appends role-specific automatic context after selected references and skills.
    #[must_use]
    pub fn with_subagent_role_context(mut self, context: impl Into<String>) -> Self {
        self.subagent_role_context = Some(context.into());
        self
    }

    /// Uses an already-persisted prompt command id for this run.
    #[must_use]
    pub fn with_prompt_command_id(mut self, command_id: impl Into<String>) -> Self {
        self.prompt_command_id = Some(command_id.into());
        self
    }

    /// Records the submitter's opaque idempotency key with this request.
    #[must_use]
    pub fn with_submission_key(mut self, key: impl Into<String>) -> Self {
        self.submission_key = Some(key.into());
        self
    }

    /// Creates a question in the selected session mode.
    #[must_use]
    pub fn ask_mode(visible_text: impl Into<String>) -> Self {
        Self::new(visible_text).with_prompt_intent(PromptIntent::Ask)
    }

    /// Creates a request that continues the active task.
    #[must_use]
    pub fn continue_task(visible_text: impl Into<String>) -> Self {
        Self::new(visible_text).with_prompt_intent(PromptIntent::Continue)
    }

    /// Returns goal metadata when this input belongs to a goal.
    #[must_use]
    pub const fn goal_context(&self) -> Option<&GoalContext> {
        match &self.task_intent {
            TaskIntent::Goal { goal } => Some(goal),
            _ => None,
        }
    }

    /// Creates run input for implementing an accepted plan artifact.
    #[must_use]
    pub fn accepted_plan_artifact(
        plan_markdown: impl Into<String>,
        context: AcceptedPlanContext,
        artifact: PlanArtifactIdentity,
    ) -> Self {
        Self::plan_implementation_artifact(
            IMPLEMENT_ACCEPTED_PLAN_USER_TURN,
            plan_markdown,
            context,
            artifact,
        )
    }

    /// Creates run input for steering an accepted plan implementation.
    #[must_use]
    pub fn plan_implementation_artifact(
        visible_text: impl Into<String>,
        plan_markdown: impl Into<String>,
        context: AcceptedPlanContext,
        artifact: PlanArtifactIdentity,
    ) -> Self {
        Self::new(visible_text)
            .with_task_intent(TaskIntent::PlanImplement { artifact, context })
            .with_plan_markdown(plan_markdown)
    }

    /// Creates a realtime follow-up request from another input.
    #[must_use]
    pub fn realtime_follow_up(mut self) -> Self {
        self.prompt_intent = PromptIntent::RealtimeFollowUp;
        self
    }
    /// Returns the user-visible text persisted as the user turn.
    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    /// Replaces only the user-visible text while preserving every typed attachment.
    #[must_use]
    pub fn with_visible_text(mut self, visible_text: impl Into<String>) -> Self {
        self.visible_text = visible_text.into();
        self
    }

    /// Returns the selected prompt references for this run.
    #[must_use]
    pub fn references(&self) -> &[RunReference] {
        &self.references
    }

    /// Returns the selected Agent Skills for this run.
    #[must_use]
    pub fn skills(&self) -> &[RunSkill] {
        &self.skills
    }

    /// Returns selected subagent mentions for this run.
    #[must_use]
    pub fn subagent_mentions(&self) -> &[RunSubagentMention] {
        &self.subagent_mentions
    }

    /// Returns exact selected skill and subagent occurrence ranges.
    pub fn selected_mention_ranges(&self) -> impl Iterator<Item = &Range<usize>> {
        self.skills.iter().filter_map(RunSkill::text_range).chain(
            self.subagent_mentions
                .iter()
                .filter_map(RunSubagentMention::text_range),
        )
    }

    /// Returns background subagent completions supplied to the model.
    #[must_use]
    pub fn subagent_completions(&self) -> &[PromptCommandSubagentCompletion] {
        &self.subagent_completions
    }

    /// Returns plugin status notices supplied to the model.
    #[must_use]
    pub fn plugin_notices(&self) -> &[PluginNotice] {
        &self.plugin_notices
    }

    #[must_use]
    pub fn user_subagent_actions(&self) -> &[UserSubagentAction] {
        &self.user_subagent_actions
    }

    /// Returns whether this input carries boundary updates rather than only user text.
    #[must_use]
    pub fn has_boundary_updates(&self) -> bool {
        !self.subagent_completions.is_empty()
            || !self.plugin_notices.is_empty()
            || !self.user_subagent_actions.is_empty()
    }

    /// Returns the point-in-time session worker snapshot.
    #[must_use]
    pub fn session_workers(&self) -> &[SubagentRunPresentation] {
        &self.session_workers
    }

    /// Returns the number of session workers omitted from the bounded reminder.
    #[must_use]
    pub fn omitted_session_workers(&self) -> usize {
        self.omitted_session_workers
    }

    /// Returns image attachments for this run.
    #[must_use]
    pub fn images(&self) -> &[RunImage] {
        &self.images
    }

    /// Returns the prompt intent attached to this run.
    #[must_use]
    pub const fn prompt_intent(&self) -> PromptIntent {
        self.prompt_intent
    }

    /// Returns the task intent attached to this run.
    #[must_use]
    pub const fn task_intent(&self) -> &TaskIntent {
        &self.task_intent
    }

    #[must_use]
    pub(crate) fn subagent_role_context(&self) -> Option<&str> {
        self.subagent_role_context.as_deref()
    }

    /// Returns plan guidance text when this run is plan-specific.
    #[must_use]
    pub(crate) fn plan_guidance(&self, cwd: &std::path::Path) -> Option<String> {
        crate::plan_guidance::render(&self.task_intent, self.plan_markdown.as_deref(), cwd)
    }

    /// The accepted plan's stages as the initial task list, when this input
    /// starts implementing one.
    #[must_use]
    pub(crate) fn plan_stage_status(&self) -> Option<mimir_tools::status_update::StatusSnapshot> {
        crate::plan_guidance::stage_status(&self.task_intent, self.plan_markdown.as_deref())
    }

    /// Whether this input runs in Plan mode when `requested_mode` is active.
    #[must_use]
    pub(crate) fn targets_plan(&self, requested_mode: mimir_types::SessionMode) -> bool {
        match &self.task_intent {
            TaskIntent::PlanDraft => true,
            TaskIntent::PlanImplement { .. } | TaskIntent::Goal { .. } => false,
            TaskIntent::Mode { mode } => *mode == mimir_types::SessionMode::Plan,
            TaskIntent::Task => requested_mode == mimir_types::SessionMode::Plan,
        }
    }

    /// The wrapped user turn. Messages sent in Plan mode carry `mode="plan"`,
    /// a cheap per-turn reminder that never changes the cached prefix.
    #[must_use]
    pub(crate) fn model_text(&self, plan: bool) -> String {
        if self.visible_text.is_empty() && self.has_boundary_updates() {
            return String::new();
        }
        let mode = if plan { " mode=\"plan\"" } else { "" };
        let text = self.visible_text.trim();
        match self.prompt_intent {
            PromptIntent::RealtimeFollowUp => format!(
                "<issue_update{mode}>\n<real_time_follow_up>\n{text}\n</real_time_follow_up>\n</issue_update>"
            ),
            PromptIntent::Continue => format!("<issue_update{mode}>\n{text}\n</issue_update>"),
            PromptIntent::Fresh | PromptIntent::Ask => {
                format!("<issue_description{mode}>\n{text}\n</issue_description>")
            }
        }
    }

    /// Captures only typed request-local values safe for delegation.
    #[must_use]
    pub fn delegation_context(
        &self,
        parent_mode: mimir_types::SessionMode,
        history: &[mimir_types::Message],
    ) -> DelegationContextSnapshot {
        let issue_updates = authored_issue_updates(history, Some(&self.visible_text));
        let plan_artifact = match &self.task_intent {
            TaskIntent::PlanImplement { artifact, .. } => Some(artifact.clone()),
            _ => None,
        };
        DelegationContextSnapshot {
            current_request: self.visible_text.clone(),
            references: self.references.clone(),
            skills: self.skills.clone(),
            task_intent: self.task_intent.clone(),
            plan_markdown: self.plan_markdown.clone(),
            plan_artifact,
            issue_updates,
            parent_mode,
        }
    }

    /// Uses an absolute execution window for this run.
    #[must_use]
    pub fn with_execution_window(mut self, window: crate::ExecutionWindow) -> Self {
        self.execution_window = Some(window);
        self
    }

    /// Returns the absolute execution window, when bounded.
    #[must_use]
    pub const fn execution_window(&self) -> Option<&crate::ExecutionWindow> {
        self.execution_window.as_ref()
    }

    /// Returns the persisted prompt command id supplied by the caller.
    #[must_use]
    pub fn prompt_command_id(&self) -> Option<&str> {
        self.prompt_command_id.as_deref()
    }

    /// Returns the submitter's idempotency key, when one was supplied.
    #[must_use]
    pub fn submission_key(&self) -> Option<&str> {
        self.submission_key.as_deref()
    }

    /// Builds the persisted prompt command lifecycle entry for this input.
    #[must_use]
    pub fn prompt_command(
        &self,
        command_id: impl Into<String>,
        status: PromptCommandStatus,
    ) -> SessionPromptCommand {
        SessionPromptCommand {
            command_id: command_id.into(),
            status,
            text: self.visible_text().to_string(),
            references: self
                .references()
                .iter()
                .map(PromptCommandReference::from)
                .collect(),
            skills: self.skills().iter().map(PromptCommandSkill::from).collect(),
            subagents: self
                .subagent_mentions()
                .iter()
                .map(PromptCommandSubagentMention::from)
                .collect(),
            subagent_completions: self.subagent_completions().to_vec(),
            plugin_notices: self.plugin_notices.clone(),
            images: self.images().iter().map(PromptCommandImage::from).collect(),
            prompt_intent: self.prompt_intent(),
            task_intent: self.task_intent().clone(),
            submission_key: self.submission_key.clone(),
        }
    }

    #[must_use]
    pub(crate) fn with_effective_visible_text(mut self, visible_text: String) -> Self {
        self.visible_text = visible_text;
        self
    }
}
impl RunImage {
    /// Creates a run image attachment from a source descriptor.
    #[must_use]
    pub fn new(placeholder: impl Into<String>, source: ImageSource) -> Self {
        Self {
            placeholder: placeholder.into(),
            source,
        }
    }

    /// Creates a run image attachment from a local file path.
    #[must_use]
    pub fn local_path(
        placeholder: impl Into<String>,
        path: impl Into<String>,
        detail: Option<ImageDetail>,
    ) -> Self {
        Self::new(placeholder, ImageSource::local_path(path, detail))
    }

    /// Creates a run image attachment from a session artifact path.
    #[must_use]
    pub fn session_artifact(
        placeholder: impl Into<String>,
        path: impl Into<String>,
        detail: Option<ImageDetail>,
    ) -> Self {
        Self::new(placeholder, ImageSource::session_artifact(path, detail))
    }

    /// Returns the user-visible image placeholder.
    #[must_use]
    pub fn placeholder(&self) -> &str {
        &self.placeholder
    }

    /// Returns the image source descriptor.
    #[must_use]
    pub const fn source(&self) -> &ImageSource {
        &self.source
    }
}

impl RunReference {
    /// Creates a selected prompt reference.
    #[must_use]
    pub fn new(
        visible_text: impl Into<String>,
        path: impl Into<PathBuf>,
        kind: RunReferenceKind,
    ) -> Self {
        Self {
            visible_text: visible_text.into(),
            path: path.into(),
            kind,
            line_range: None,
        }
    }

    /// Adds a one-based inclusive line range.
    #[must_use]
    pub fn with_line_range(mut self, line_range: LineRange) -> Self {
        self.line_range = Some(line_range);
        self
    }

    /// Returns the user-visible token that selected this reference.
    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    /// Returns the referenced path.
    #[must_use]
    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    /// Returns the referenced filesystem kind.
    #[must_use]
    pub const fn kind(&self) -> RunReferenceKind {
        self.kind
    }

    /// Returns the selected line range, when present.
    #[must_use]
    pub const fn line_range(&self) -> Option<LineRange> {
        self.line_range
    }
}

impl RunSkill {
    /// Creates a selected Agent Skill.
    #[must_use]
    pub fn new(
        visible_text: impl Into<String>,
        name: impl Into<String>,
        path: Option<PathBuf>,
        text_range: Option<Range<usize>>,
    ) -> Self {
        Self {
            visible_text: visible_text.into(),
            name: name.into(),
            path,
            text_range,
        }
    }

    /// Returns the user-visible token that selected this skill.
    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    /// Returns the selected skill name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the exact selected `SKILL.md` path for disk skills.
    #[must_use]
    pub fn path(&self) -> Option<&std::path::Path> {
        self.path.as_deref()
    }

    /// Returns the exact byte range selected in the visible prompt, when present.
    #[must_use]
    pub fn text_range(&self) -> Option<&Range<usize>> {
        self.text_range.as_ref()
    }
}

impl RunSubagentMention {
    /// Creates a selected subagent mention.
    #[must_use]
    pub fn new(
        visible_text: impl Into<String>,
        name: impl Into<String>,
        description: impl Into<String>,
        text_range: Option<Range<usize>>,
    ) -> Self {
        Self {
            visible_text: visible_text.into(),
            name: name.into(),
            description: description.into(),
            text_range,
        }
    }

    /// Returns the user-visible token that selected this subagent.
    #[must_use]
    pub fn visible_text(&self) -> &str {
        &self.visible_text
    }

    /// Returns the selected subagent name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the selected subagent description.
    #[must_use]
    pub fn description(&self) -> &str {
        &self.description
    }

    /// Returns the exact byte range selected in the visible prompt, when present.
    #[must_use]
    pub fn text_range(&self) -> Option<&Range<usize>> {
        self.text_range.as_ref()
    }
}

impl LineRange {
    /// Creates a one-based inclusive line range.
    #[must_use]
    pub fn new(start: usize, end: usize) -> Self {
        let start = start.max(1);
        let end = end.max(start);
        Self { start, end }
    }

    /// Returns the first selected line.
    #[must_use]
    pub const fn start(self) -> usize {
        self.start
    }

    /// Returns the last selected line.
    #[must_use]
    pub const fn end(self) -> usize {
        self.end
    }
}

impl From<&RunReference> for PromptCommandReference {
    fn from(reference: &RunReference) -> Self {
        Self {
            visible_text: reference.visible_text().to_string(),
            path: reference.path().to_path_buf(),
            kind: PromptCommandReferenceKind::from(reference.kind()),
            line_range: reference.line_range().map(PromptCommandLineRange::from),
        }
    }
}

impl From<RunReferenceKind> for PromptCommandReferenceKind {
    fn from(kind: RunReferenceKind) -> Self {
        match kind {
            RunReferenceKind::File => Self::File,
            RunReferenceKind::Directory => Self::Directory,
        }
    }
}

impl From<LineRange> for PromptCommandLineRange {
    fn from(range: LineRange) -> Self {
        Self {
            start: range.start(),
            end: range.end(),
        }
    }
}

impl From<&RunSkill> for PromptCommandSkill {
    fn from(skill: &RunSkill) -> Self {
        Self {
            visible_text: skill.visible_text().to_string(),
            name: skill.name().to_string(),
            path: skill.path().map(std::path::Path::to_path_buf),
            text_range: skill.text_range().map(|range| PromptCommandTextRange {
                start: range.start,
                end: range.end,
            }),
        }
    }
}

impl From<&RunSubagentMention> for PromptCommandSubagentMention {
    fn from(mention: &RunSubagentMention) -> Self {
        Self {
            visible_text: mention.visible_text().to_string(),
            name: mention.name().to_string(),
            description: mention.description().to_string(),
            text_range: mention.text_range().map(|range| PromptCommandTextRange {
                start: range.start,
                end: range.end,
            }),
        }
    }
}

impl From<&RunImage> for PromptCommandImage {
    fn from(image: &RunImage) -> Self {
        Self {
            placeholder: image.placeholder().to_string(),
            source: image.source().clone(),
        }
    }
}

impl FromStr for LineRange {
    type Err = ParseLineRangeError;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        if value.is_empty() {
            return Err(ParseLineRangeError);
        }

        if let Some((start, end)) = value.split_once('-') {
            let start = start.parse().map_err(|_| ParseLineRangeError)?;
            let end = end.parse().map_err(|_| ParseLineRangeError)?;
            return Ok(Self::new(start, end));
        }

        let line = value.parse().map_err(|_| ParseLineRangeError)?;
        Ok(Self::new(line, line))
    }
}

impl fmt::Display for ParseLineRangeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("invalid line range")
    }
}

impl std::error::Error for ParseLineRangeError {}

/// User-authored requests retained through structural checkpoints.
pub(crate) fn authored_issue_updates(
    history: &[mimir_types::Message],
    current_request: Option<&str>,
) -> Vec<String> {
    let mut authored = Vec::new();
    for message in history {
        let mimir_types::Message::User(user) = message else {
            continue;
        };
        let is_checkpoint = user
            .details
            .get("history_checkpoint")
            .and_then(serde_json::Value::as_bool)
            == Some(true);
        if is_checkpoint {
            authored.extend(
                user.details
                    .get(crate::history_compression::CHECKPOINT_ISSUE_UPDATES_KEY)
                    .and_then(serde_json::Value::as_array)
                    .into_iter()
                    .flatten()
                    .filter_map(serde_json::Value::as_str)
                    .map(str::to_string),
            );
            continue;
        }
        if user.details.get("checkpoint_artifacts").is_none() {
            let text = message.display_text();
            if !text.trim().is_empty() && current_request != Some(text.as_str()) {
                authored.push(text);
            }
        }
    }
    crate::history_compression::bounded_issue_updates(authored)
}
