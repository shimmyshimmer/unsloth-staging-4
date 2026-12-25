// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Configured command-process transport for Agent Interception and Session Observation.
//!
//! Runtime mutation authority is owned by `mimir-agent`; this crate only
//! preserves the configured JSON/process protocol and its fail-open behavior.

mod command;

pub use command::*;
