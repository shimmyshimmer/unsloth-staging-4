// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! State belongs to one WebAssembly activation. Handlers borrow that state,
//! allowing independent async calls to progress together.
#![allow(async_fn_in_trait)]
use crate::{CallContext, exports, raw::agent_types};

/// Construct the Rust state shared by this activation's selected callbacks.
/// Use interior mutability for state changes; release mutable borrows before awaiting.
pub trait Plugin: Sized + 'static {
    async fn activate(context: &CallContext) -> Result<Self, String>;
}

/// One selected runtime frontend lifetime. Use native WASI byte streams for
/// transport; session execution and recovery remain host-owned.
pub trait Frontend: Plugin {
    async fn run(&self, context: &CallContext) -> Result<(), String>;
}

/// Async work with a lifetime explicitly owned by a retained service resource.
pub trait Services: Plugin {
    async fn run_service(
        &self,
        context: &CallContext,
        name: &str,
        input: crate::raw::json::JsonValue,
    ) -> Result<(), String>;
}

/// Answers calls to the services listed under `[services] provides`.
pub trait BusProvider: Plugin {
    async fn handle(
        &self,
        context: &CallContext,
        service: &str,
        method: &str,
        input: serde_json::Value,
    ) -> Result<serde_json::Value, String>;
}

/// Normalized inference callback for an activation-owned provider contribution.
pub trait ModelProvider: Plugin {
    async fn infer(
        &self,
        context: &CallContext,
        invocation: exports::provider_handler::Invocation,
        request: agent_types::ModelRequest,
    ) -> Result<exports::provider_handler::Response, String>;
}

pub trait Commands: Plugin {
    async fn command(
        &self,
        context: &CallContext,
        request: exports::human_command_handler::CommandRequest,
    ) -> Result<exports::human_command_handler::CommandOutcome, String>;
}

pub trait LazySkills: Plugin {
    async fn load_skill(
        &self,
        context: &CallContext,
        request: exports::lazy_skill_handler::PromptRequest,
    ) -> Result<String, String>;
}

pub trait Observations: Plugin {
    async fn observe(
        &self,
        context: &CallContext,
        observation: crate::raw::session_observation::Observation,
    );
}

pub trait Tui: Plugin {
    /// Handles input that reached one of this activation's handlers. `handler`
    /// is a fresh borrow, so compare `handler.id()` with the `id()` of the
    /// handlers you retain to tell which one fired.
    async fn input(
        &self,
        context: &CallContext,
        handler: &crate::raw::tui_broker::InputHandler,
        surface: &crate::raw::tui_broker::SurfaceHandle,
        event: crate::raw::tui_broker::InputEvent,
    ) -> Result<crate::raw::tui_broker::Disposition, String>;
}

pub trait Completions: Plugin {
    async fn complete(
        &self,
        context: &CallContext,
        request: crate::exports::completion_handler::Request,
    ) -> Result<Vec<crate::exports::completion_handler::Candidate>, String>;
}

pub trait TurnInput: Plugin {
    async fn intercept_turn_input(
        &self,
        context: &CallContext,
        handler: &str,
        input: agent_types::TurnInput,
    ) -> Result<agent_types::TurnInputOutcome, String>;
}

pub trait ModelRequest: Plugin {
    async fn intercept_model_request(
        &self,
        context: &CallContext,
        handler: &str,
        request: agent_types::ModelRequest,
    ) -> Result<agent_types::ModelRequestOutcome, String>;
}

pub trait ModelResponseStream: Plugin {
    async fn intercept_model_response_stream(
        &self,
        context: &CallContext,
        handler: &str,
    ) -> Result<agent_types::ModelResponseStream, String>;
}

pub trait ToolPreExecution: Plugin {
    async fn intercept_tool_pre_execution(
        &self,
        context: &CallContext,
        handler: &str,
        input: agent_types::ToolPreExecution,
    ) -> Result<agent_types::ToolPreExecutionOutcome, String>;
}

/// Raw tool execution for tools published with `raw::tool_catalog`; typed
/// [`Tool`](crate::Tool)s are simpler.
pub trait ToolExecution: Plugin {
    async fn intercept_tool_execution(
        &self,
        context: &CallContext,
        handler: &str,
        input: agent_types::ToolExecution,
    ) -> Result<agent_types::ToolResult, String>;
}

pub trait ToolPostExecution: Plugin {
    async fn intercept_tool_post_execution(
        &self,
        context: &CallContext,
        handler: &str,
        input: agent_types::ToolPostExecution,
    ) -> Result<agent_types::ToolPostExecution, String>;
}

pub trait TurnStopping: Plugin {
    async fn intercept_turn_stopping(
        &self,
        context: &CallContext,
        handler: &str,
        input: agent_types::TurnStopping,
    ) -> Result<agent_types::TurnStoppingOutcome, String>;
}

/// Wraps native shell commands in a launcher program, such as a container,
/// a jail, or a development-environment wrapper. Register a handler at
/// `Point::ShellLaunch` during activation.
pub trait ShellLaunch: Plugin {
    /// `Ok(None)` starts the command directly, `Ok(Some)` through the
    /// launcher, and `Err` refuses it with a reason the model reads.
    async fn intercept_shell_launch(
        &self,
        context: &CallContext,
        handler: &str,
        launch: agent_types::ShellLaunch,
    ) -> Result<Option<agent_types::ShellLauncher>, String>;
}
