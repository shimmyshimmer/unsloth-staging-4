// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Agent Skills discovery and loading for Mimir.
//!
//! Supported disk format:
//! - `<skills-root>/<name>/SKILL.md` with YAML frontmatter containing `name`
//!   and `description`. `disable-model-invocation: true` leaves the skill out
//!   of the model's skill list while keeping it readable by name.

pub mod bundled;
pub mod discovery;

use serde::{Deserialize, Serialize};

/// Metadata about a discovered skill.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SkillMeta {
    /// Kebab-case skill name.
    pub name: String,
    /// One-line description from frontmatter.
    pub description: String,
    /// Absolute or repo-relative path to `SKILL.md` when loaded from disk.
    pub path: Option<String>,
    /// Whether this is a built-in bundled skill.
    pub bundled: bool,
}

/// A loaded skill ready for expansion.
#[derive(Debug, Clone)]
pub struct LoadedSkill {
    pub meta: SkillMeta,
    pub listing: crate::prompt_context::SkillListing,
    /// Markdown body (frontmatter stripped).
    pub content: String,
}
