// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Role-specific runtime context and skill assembly for subagent attempts.

use std::fmt::Write as _;

use mimir_agent::RunSkill;
use mimir_types::SubagentRole;

pub(crate) async fn role_context(
    cwd: &std::path::Path,
    role: Option<SubagentRole>,
) -> Result<Option<String>, String> {
    if role == Some(SubagentRole::Review) {
        return super::review_context::capture(cwd).await.map(Some);
    }
    if !matches!(role, Some(SubagentRole::Explore | SubagentRole::Plan)) {
        return Ok(None);
    }
    let mut context = String::from("### Concise Git context\n");
    if mimir_tools::tool_primitives::git::is_git_worktree(cwd) {
        let status = mimir_tools::tool_primitives::git::status(cwd)
            .await
            .map_err(|error| error.to_string())?;
        let _ = writeln!(
            context,
            "Branch: {}",
            status.branch.as_deref().unwrap_or("(detached)")
        );
        for file in status.files.iter().take(100) {
            let _ = writeln!(context, "- {} {}", file.status, file.path);
        }
        if status.files.len() > 100 {
            let _ = writeln!(
                context,
                "- [{} additional paths omitted]",
                status.files.len() - 100
            );
        }
    } else {
        context.push_str("Not inside a Git worktree.\n");
    }
    Ok(Some(context))
}

pub(crate) fn merge_skills(selected: &[RunSkill], preloaded: &[RunSkill]) -> Vec<RunSkill> {
    let mut merged = Vec::new();
    for skill in selected.iter().chain(preloaded) {
        if !merged.iter().any(|existing: &RunSkill| {
            existing.name() == skill.name() && existing.path() == skill.path()
        }) {
            merged.push(skill.clone());
        }
    }
    merged
}
