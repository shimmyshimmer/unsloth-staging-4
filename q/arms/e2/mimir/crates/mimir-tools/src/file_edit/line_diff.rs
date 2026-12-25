// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! A tolerant match applied as a line diff of `old_string` against
//! `new_string`, so it never rewrites text the model did not mean to change.

use super::matching::fold;
use super::{Document, Span, lines_of, places};

/// A tolerant match applied as a line diff.
pub(super) struct AppliedLines {
    pub(super) lines: Vec<String>,
    pub(super) reindented: bool,
}

/// Why a line-by-line match cannot be applied: a line of `old_string` the
/// edit changes differs from the file.
pub(super) struct ChangedLine {
    /// 0-based line of `old_string`.
    index: usize,
    /// Whether the edit rewrites the line, rather than only removing it.
    rewritten: bool,
}

impl ChangedLine {
    pub(super) fn message(&self, document: &Document<'_>, span: Span, tolerated: &str) -> String {
        let (lines, rule) = if self.rewritten {
            (
                "lines the edit rewrites",
                "apart from whitespace at their ends",
            )
        } else {
            (
                "lines the edit removes",
                "apart from whitespace and typography",
            )
        };
        format!(
            "line {} of old_string differs from the file there; nothing was changed. old_string matched {} {tolerated}, but {lines} must match the file {rule}. Current rows:\n{}",
            self.index + 1,
            places(&[span]),
            document.block_rows(span),
        )
    }
}

/// Applies the line diff of `old` against `new` to `block`, the file text
/// `old` matched line for line.
///
/// Lines both strings keep are copied from the file. A model may misremember
/// context, never the lines it changes: lines the diff rewrites must equal
/// their file lines apart from whitespace at their ends, so no character the
/// file has there is silently retyped, and lines it only removes must equal
/// them apart from what [`fold`] ignores. New lines take the file's
/// indentation when every one of them maps onto it, and keep their own
/// otherwise; a line rewritten one for one keeps trailing whitespace the
/// model dropped when it copied the line.
pub(super) fn apply_lines(block: &str, old: &str, new: &str) -> Result<AppliedLines, ChangedLine> {
    let block_lines = block.split('\n').collect::<Vec<_>>();
    let old_lines = lines_of(old);
    let new_lines = if new.is_empty() {
        Vec::new()
    } else {
        lines_of(new)
    };
    debug_assert_eq!(
        block_lines.len(),
        old_lines.len(),
        "a line-by-line match spans old_string's lines"
    );
    let indents = IndentMap::new(&old_lines, &block_lines);
    // New lines as given, and as re-indented while every one maps.
    let mut given = Vec::with_capacity(new_lines.len());
    let mut placed = Some(Vec::with_capacity(new_lines.len()));
    let mut reindented = false;
    for op in similar::capture_diff_slices(similar::Algorithm::Myers, &old_lines, &new_lines) {
        let (tag, old_range, new_range) = op.as_tag_tuple();
        if tag == similar::DiffTag::Equal {
            for line in &block_lines[old_range] {
                given.push((*line).to_string());
                if let Some(placed) = &mut placed {
                    placed.push((*line).to_string());
                }
            }
            continue;
        }
        let rewritten = old_range.start..old_range.start + new_range.len().min(old_range.len());
        if let Some(index) = old_range.clone().find(|&index| {
            let (file, copied) = (block_lines[index], old_lines[index]);
            if rewritten.contains(&index) {
                file.trim() != copied.trim()
            } else {
                fold(file) != fold(copied)
            }
        }) {
            return Err(ChangedLine {
                index,
                rewritten: rewritten.contains(&index),
            });
        }
        let one_to_one = old_range.len() == new_range.len();
        for (offset, index) in new_range.enumerate() {
            let line = new_lines[index];
            if line.trim().is_empty() {
                given.push(line.to_string());
                if let Some(placed) = &mut placed {
                    placed.push(line.to_string());
                }
                continue;
            }
            let paired = (offset < old_range.len()).then_some(old_range.start + offset);
            let content = line.trim_start_matches([' ', '\t']);
            let indent = &line[..line.len() - content.len()];
            // Trailing whitespace of the file line a copied line replaces.
            let trailing = paired
                .filter(|_| one_to_one)
                .map(|paired| (old_lines[paired], block_lines[paired]))
                .filter(|(copied, _)| !copied.trim().is_empty() && *copied == copied.trim_end())
                .filter(|_| content == content.trim_end())
                .map_or("", |(_, file)| &file[file.trim_end().len()..]);
            given.push(format!("{indent}{content}{trailing}"));
            match indents.map(indent, paired) {
                Some(mapped) => {
                    reindented |= mapped != indent;
                    if let Some(placed) = &mut placed {
                        placed.push(format!("{mapped}{content}{trailing}"));
                    }
                }
                None => placed = None,
            }
        }
    }
    Ok(match placed {
        Some(lines) => AppliedLines { lines, reindented },
        None => AppliedLines {
            lines: given,
            reindented: false,
        },
    })
}

/// Leading spaces and tabs.
fn indent_of(line: &str) -> &str {
    &line[..line.len() - line.trim_start_matches([' ', '\t']).len()]
}

/// How `old_string`'s indentation maps onto the file's, learned from the
/// lines a tolerant match paired.
struct IndentMap<'a> {
    /// Indentation of each `old_string` line and of its file line, when
    /// both have text.
    lines: Vec<Option<(&'a str, &'a str)>>,
    /// The distinct pairs among `lines`.
    pairs: Vec<(&'a str, &'a str)>,
}

impl<'a> IndentMap<'a> {
    fn new(old_lines: &[&'a str], block_lines: &[&'a str]) -> Self {
        let lines = old_lines
            .iter()
            .zip(block_lines)
            .map(|(old, file)| {
                (!old.trim().is_empty() && !file.trim().is_empty())
                    .then(|| (indent_of(old), indent_of(file)))
            })
            .collect::<Vec<_>>();
        let mut pairs = Vec::new();
        for pair in lines.iter().flatten() {
            if !pairs.contains(pair) {
                pairs.push(*pair);
            }
        }
        Self { lines, pairs }
    }

    /// The file's indentation for a new line indented `indent`, which
    /// replaces the `old_string` line `paired`, if any.
    fn map(&self, indent: &str, paired: Option<usize>) -> Option<String> {
        if let Some(Some((old, file))) = paired.map(|index| self.lines[index])
            && old == indent
        {
            return Some(file.to_string());
        }
        if self.pairs.iter().all(|(old, file)| old == file) {
            return Some(indent.to_string());
        }
        let mut seen = self
            .pairs
            .iter()
            .filter(|(old, _)| *old == indent)
            .map(|(_, file)| *file);
        if let Some(file) = seen.next() {
            return seen.all(|other| other == file).then(|| file.to_string());
        }
        self.shifted(indent).or_else(|| self.by_levels(indent))
    }

    /// `indent` shifted by the prefix every pair adds or removes.
    fn shifted(&self, indent: &str) -> Option<String> {
        let (old, file) = self.pairs.first()?;
        if let Some(added) = file.strip_prefix(old)
            && self
                .pairs
                .iter()
                .all(|(old, file)| file.strip_prefix(old) == Some(added))
        {
            return Some(format!("{added}{indent}"));
        }
        if let Some(removed) = old.strip_prefix(file)
            && self
                .pairs
                .iter()
                .all(|(old, file)| old.strip_prefix(file) == Some(removed))
        {
            return indent.strip_prefix(removed).map(str::to_string);
        }
        None
    }

    /// `indent` converted by indentation level, when each side indents in
    /// one unit (tabs, or a number of spaces) and every pair is the same
    /// number of levels apart.
    fn by_levels(&self, indent: &str) -> Option<String> {
        let old_unit = IndentUnit::of(self.pairs.iter().map(|(old, _)| *old))?;
        let file_unit = IndentUnit::of(self.pairs.iter().map(|(_, file)| *file))?;
        let levels = self
            .pairs
            .iter()
            .map(|(old, file)| Some((old_unit.levels(old)?, file_unit.levels(file)?)))
            .collect::<Option<Vec<_>>>()?;
        let (old_base, file_base) = *levels.first()?;
        if !levels
            .iter()
            .all(|(old, file)| old + file_base == file + old_base)
        {
            return None;
        }
        let level = (old_unit.levels(indent)? + file_base).checked_sub(old_base)?;
        Some(file_unit.ch.to_string().repeat(level * file_unit.width))
    }
}

/// One level of indentation: a tab, or a number of spaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct IndentUnit {
    ch: char,
    width: usize,
}

impl IndentUnit {
    /// The unit all of `indents` are made of, if they share one.
    fn of<'a>(indents: impl Iterator<Item = &'a str>) -> Option<Self> {
        let mut unit: Option<Self> = None;
        for indent in indents.filter(|indent| !indent.is_empty()) {
            let ch = indent.chars().next()?;
            if indent.chars().any(|other| other != ch) || unit.is_some_and(|unit| unit.ch != ch) {
                return None;
            }
            let width = if ch == '\t' {
                1
            } else {
                gcd(unit.map_or(0, |unit| unit.width), indent.len())
            };
            unit = Some(Self { ch, width });
        }
        unit
    }

    /// How many units `indent` is, if it is made of whole units.
    fn levels(self, indent: &str) -> Option<usize> {
        (indent.chars().all(|ch| ch == self.ch) && indent.len().is_multiple_of(self.width))
            .then(|| indent.len() / self.width)
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}
