// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Markdown helpers shared by plans, skills, subagent definitions and memory.

/// Split a document that opens with a `---` frontmatter block into its YAML
/// and body. A leading BOM, CRLF line endings and trailing whitespace on the
/// delimiter lines are accepted. `None` when there is no complete block.
#[must_use]
pub fn split_frontmatter(markdown: &str) -> Option<(&str, &str)> {
    let markdown = markdown.strip_prefix('\u{feff}').unwrap_or(markdown);
    let (open, after_open) = markdown.split_once('\n')?;
    if open.trim_end() != "---" {
        return None;
    }
    let mut yaml_len = 0;
    for line in after_open.split_inclusive('\n') {
        if line.trim_end() == "---" {
            return Some((
                &after_open[..yaml_len],
                &after_open[yaml_len + line.len()..],
            ));
        }
        yaml_len += line.len();
    }
    None
}

/// The body after a frontmatter block, or the whole document without one.
#[must_use]
pub fn strip_frontmatter(markdown: &str) -> &str {
    split_frontmatter(markdown).map_or(markdown, |(_, body)| body)
}

/// Each line with whether it is ordinary text: fence delimiters and the lines
/// between them are not. Fences may be indented (e.g. inside list items).
pub fn fenced_lines(markdown: &str) -> impl Iterator<Item = (&str, bool)> {
    let mut fence = Fence::default();
    markdown
        .lines()
        .map(move |line| (line, fence.outside(line)))
}

/// Fenced-code state across consecutive lines.
#[derive(Debug, Default)]
pub(crate) struct Fence(Option<(char, usize)>);

impl Fence {
    /// Advances past `line`; true when it is ordinary text rather than a fence
    /// delimiter or fenced content.
    pub(crate) fn outside(&mut self, line: &str) -> bool {
        let text = line.trim();
        let marker = text.chars().next().unwrap_or_default();
        let count = text.chars().take_while(|ch| *ch == marker).count();
        let was_fenced = self.0.is_some();
        if let Some((open, length)) = self.0 {
            if marker == open && count >= length && text[count..].trim().is_empty() {
                self.0 = None;
            }
        } else if matches!(marker, '`' | '~') && count >= 3 {
            self.0 = Some((marker, count));
        }
        !was_fenced && self.0.is_none()
    }
}
