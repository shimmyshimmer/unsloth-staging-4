// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Shared execution lifecycle vocabulary.

use serde::{Deserialize, Serialize};

/// Identifies where an execution budget originated.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionBudgetSource {
    /// Interactive execution without a time limit.
    InteractiveUnbounded,
    /// A timeout configured for a root agent run.
    ConfiguredRoot,
    /// A child deadline inherited from its parent or set by its definition.
    SubagentAllocation,
}

/// Authoritative terminal cause for an execution run.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionTerminalCause {
    Completed,
    UserCancelled,
    ParentCancelled,
    Deadline,
    ProviderFailure,
    Error,
}
