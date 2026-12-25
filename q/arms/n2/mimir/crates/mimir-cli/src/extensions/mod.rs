// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Native extension management. Configuration and live resources remain owned
//! by their category; this module projects them for human management.
use std::path::PathBuf;

pub(crate) mod edit;
mod inventory;
mod live;
pub(crate) mod plugins;

pub(crate) use inventory::SkillSnapshot;

/// Durable mutation and live application are different outcomes; diagnostics
/// never turn a partial application into an unconditional success message.
#[derive(Debug)]
pub(crate) enum ExtensionOutcome {
    Saved {
        removed: bool,
    },
    Applied {
        diagnostics: Vec<String>,
    },
    Reconnected {
        servers: Vec<crate::mcp::McpServerStatus>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExtensionTab {
    Hooks,
    Plugins,
    Skills,
    Mcp,
}

impl ExtensionTab {
    pub const ALL: [Self; 4] = [Self::Hooks, Self::Plugins, Self::Skills, Self::Mcp];
    pub const fn label(self) -> &'static str {
        match self {
            Self::Hooks => "Hooks",
            Self::Plugins => "Plugins",
            Self::Skills => "Skills",
            Self::Mcp => "MCP Servers",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExtensionScope {
    Effective,
    Global,
    Workspace,
}

impl ExtensionScope {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Effective => "Effective",
            Self::Global => "Global",
            Self::Workspace => "Workspace",
        }
    }
    pub const fn next(self) -> Self {
        match self {
            Self::Effective => Self::Global,
            Self::Global => Self::Workspace,
            Self::Workspace => Self::Effective,
        }
    }
}

/// Stable source identity, not the selected list position. Mutation validates
/// the corresponding document revision before touching this target.
#[derive(Debug, Clone)]
pub(crate) enum ExtensionTarget {
    Hook {
        edit: Option<crate::config::HookEdit>,
    },
    Plugin {
        id: String,
        runtime: bool,
    },
    Skill {
        name: String,
        path: Option<PathBuf>,
    },
    Mcp {
        name: String,
        edit: Option<crate::mcp::McpEdit>,
    },
    Diagnostic,
}

#[derive(Debug, Clone)]
pub(crate) struct ExtensionEntry {
    pub id: String,
    pub tab: ExtensionTab,
    pub scope: ExtensionScope,
    pub name: String,
    pub description: String,
    pub status: String,
    pub details: Vec<ExtensionDetail>,
    pub target: ExtensionTarget,
    pub enabled: bool,
    pub editable: bool,
}

/// One fact on an extension's details page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ExtensionDetail {
    Field(&'static str, String),
    /// Shown with `~` for the home directory and shortened in the middle.
    Path(&'static str, PathBuf),
    /// A diagnostic or failure reported by the owner.
    Issue(String),
}

impl ExtensionEntry {
    pub(crate) fn issue_count(&self) -> usize {
        self.details
            .iter()
            .filter(|detail| matches!(detail, ExtensionDetail::Issue(_)))
            .count()
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ExtensionInventory {
    pub entries: Vec<ExtensionEntry>,
}
