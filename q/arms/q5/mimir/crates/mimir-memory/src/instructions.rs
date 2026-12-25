// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Mimir instruction loading.
//!
//! Loads AGENTS.md instruction files from Mimir-owned locations:
//! 1. User: `~/.mimir/AGENTS.md`
//! 2. Project: `AGENTS.md`, walking from ancestors to the working directory
//! 3. Local: `.mimir/AGENTS.md`, walking from ancestors to the working directory

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Scope of a Mimir instruction file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum InstructionScope {
    User = 0,
    Project = 1,
    Local = 2,
}

/// A loaded Mimir instruction file with metadata.
#[derive(Debug, Clone)]
pub struct InstructionFileInfo {
    pub path: PathBuf,
    pub scope: InstructionScope,
    pub content: String,
    pub mtime: u64,
}

const MAX_INCLUDE_DEPTH: usize = 10;
const MAX_INCLUDE_SIZE: u64 = 40_000;

/// Load all Mimir instruction files for a project.
///
/// Files are returned in prompt order: user instructions first, then project
/// and local files from the outermost ancestor to the working directory.
#[must_use]
pub fn load_all_instruction_files(project_root: &Path) -> Vec<InstructionFileInfo> {
    load_instruction_files(project_root)
}

/// Load Mimir instruction files for a project.
///
/// User instructions are loaded first. Project and local instructions are
/// always loaded from the outermost ancestor to the working directory.
#[must_use]
pub fn load_instruction_files(project_root: &Path) -> Vec<InstructionFileInfo> {
    let mut files = Vec::new();

    if let Some(info) = dirs::home_dir()
        .map(|home| home.join(".mimir").join("AGENTS.md"))
        .and_then(|path| load_instruction_file(&path, InstructionScope::User))
    {
        files.push(info);
    }

    for dir in ancestor_dirs(project_root) {
        let project_path = dir.join("AGENTS.md");
        if let Some(info) = load_instruction_file(&project_path, InstructionScope::Project) {
            files.push(info);
        }

        let local_path = dir.join(".mimir").join("AGENTS.md");
        if let Some(info) = load_instruction_file(&local_path, InstructionScope::Local) {
            files.push(info);
        }
    }

    files
}

fn ancestor_dirs(project_root: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut current = project_root.to_path_buf();

    loop {
        dirs.push(current.clone());
        if !current.pop() {
            break;
        }
    }

    dirs.reverse();
    dirs
}

fn load_instruction_file(path: &Path, scope: InstructionScope) -> Option<InstructionFileInfo> {
    let content = std::fs::read_to_string(path).ok()?;
    if content.trim().is_empty() {
        return None;
    }

    let mtime = std::fs::metadata(path)
        .and_then(|metadata| metadata.modified())
        .ok()
        .and_then(|modified| modified.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |duration| duration.as_secs());

    let body = mimir_types::markdown::strip_frontmatter(&content).trim_start_matches('\n');
    let base_dir = path.parent().unwrap_or(Path::new("."));
    let mut visited = HashSet::new();
    visited.insert(path.to_path_buf());
    let expanded = expand_includes(body, base_dir, &mut visited, 0);

    Some(InstructionFileInfo {
        path: path.to_path_buf(),
        scope,
        content: expanded,
        mtime,
    })
}

fn expand_includes(
    content: &str,
    base_dir: &Path,
    visited: &mut HashSet<PathBuf>,
    depth: usize,
) -> String {
    if depth >= MAX_INCLUDE_DEPTH {
        return content.to_string();
    }

    let mut result = String::new();

    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(include_path) = trimmed.strip_prefix("@include ") {
            let include_path = include_path.trim();
            let expanded_path = if let Some(rest) = include_path.strip_prefix("~/") {
                let home = dirs::home_dir().unwrap_or_else(|| PathBuf::from("."));
                home.join(rest)
            } else {
                base_dir.join(include_path)
            };

            if visited.contains(&expanded_path) {
                let _ = writeln!(result, "<!-- circular @include: {include_path} -->");
                continue;
            }

            if let Ok(meta) = std::fs::metadata(&expanded_path)
                && meta.len() > MAX_INCLUDE_SIZE
            {
                let _ = writeln!(
                    result,
                    "<!-- @include too large: {include_path} ({} bytes, max {MAX_INCLUDE_SIZE}) -->",
                    meta.len(),
                );
                continue;
            }

            if let Ok(included_content) = std::fs::read_to_string(&expanded_path) {
                visited.insert(expanded_path.clone());
                let included_dir = expanded_path.parent().unwrap_or(base_dir);
                let expanded = expand_includes(&included_content, included_dir, visited, depth + 1);
                result.push_str(&expanded);
                result.push('\n');
            } else {
                let _ = writeln!(result, "<!-- @include not found: {include_path} -->");
            }
        } else {
            result.push_str(line);
            result.push('\n');
        }
    }

    result
}

/// Build a merged instruction prompt from loaded files.
#[must_use]
pub fn build_instruction_prompt(files: &[InstructionFileInfo]) -> String {
    let global = files
        .iter()
        .filter(|file| file.scope == InstructionScope::User)
        .filter_map(trimmed_content)
        .collect::<Vec<_>>()
        .join("\n\n");
    let local = files
        .iter()
        .filter(|file| file.scope != InstructionScope::User)
        .filter_map(trimmed_content)
        .collect::<Vec<_>>()
        .join("\n\n");

    if global.is_empty() && local.is_empty() {
        return String::new();
    }

    let mut prompt = String::from("<guidelines>\n");

    if !global.is_empty() {
        prompt.push_str("<guideline_source name=\"global\" priority=\"lower\">\n");
        prompt.push_str(&global);
        prompt.push_str("\n</guideline_source>\n\n");
    }

    if !local.is_empty() {
        prompt.push_str("<guideline_source name=\"local_project\" priority=\"higher\">\n");
        prompt.push_str(&local);
        prompt.push_str("\n</guideline_source>\n\n");
    }

    if !global.is_empty() && !local.is_empty() {
        prompt.push_str(
            "<priority>If global and local guidelines conflict, local_project takes precedence.</priority>\n",
        );
    }

    prompt.push_str("</guidelines>");
    prompt
}

fn trimmed_content(file: &InstructionFileInfo) -> Option<&str> {
    let content = file.content.trim();
    (!content.is_empty()).then_some(content)
}
