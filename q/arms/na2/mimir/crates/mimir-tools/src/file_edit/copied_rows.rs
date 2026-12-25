// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! What models copy along from tool output into their strings: a code fence
//! around the text, or the line-number gutters of read and grep rows. It is
//! removed only when the strings as sent match nowhere.

use super::{Document, Strings, split_final_break};
use crate::source_rows::{RowMark, split_row};

/// `old_string` and `new_string` without what a model copied along from tool
/// output, when the raw strings match nowhere.
pub(super) struct Cleaned {
    pub(super) strings: Strings,
    /// What was removed, such as "a code fence and line numbers (N<TAB>)".
    pub(super) removed: String,
    /// 1-based line a match must start on to count, when the copied gutter
    /// alone is weak evidence.
    pub(super) confirm_line: Option<usize>,
}

/// Removes a code fence wrapping `old_string` (and one wrapping
/// `new_string`), and the read (`N<TAB>`) or grep (`N:`/`N-`) gutters of
/// copied rows. `new_string` loses gutters only when they continue the rows
/// `old_string` was copied from: of the same style, numbered from the same
/// line, and on every line.
pub(super) fn clean(document: &Document<'_>, strings: &Strings) -> Result<Option<Cleaned>, String> {
    let mut removed = Vec::new();
    let (mut old, mut new) = (strings.old.clone(), strings.new.clone());
    if let Some(inner) = unfenced(&old) {
        old = inner;
        if let Some(inner) = unfenced(&new) {
            new = inner;
        }
        removed.push("a code fence");
    }
    let mut confirm_line = None;
    if let Some(gutters) = strip_gutters(&old, document.lines().len()) {
        new = match strip_new_gutters(&new, gutters.style, gutters.base) {
            NewGutters::None => new,
            NewGutters::Stripped(stripped) => stripped,
            NewGutters::Partial => {
                return Err(format!(
                    "new_string has the {} of copied rows on some lines only; nothing was changed. Send new_string without them.",
                    gutters.style.label()
                ));
            }
        };
        old = gutters.text;
        confirm_line = gutters.confirm_line;
        removed.push(gutters.style.label());
    }
    Ok((!removed.is_empty()).then(|| Cleaned {
        strings: Strings { old, new },
        removed: removed.join(" and "),
        confirm_line,
    }))
}

/// The text inside a code fence that wraps all of it.
fn unfenced(text: &str) -> Option<String> {
    let lines = text.trim_matches('\n').split('\n').collect::<Vec<_>>();
    let (opening, closing) = (lines.first()?.trim(), lines.last()?.trim());
    (lines.len() >= 3
        && opening
            .strip_prefix("```")
            .is_some_and(|language| !language.contains('`'))
        && closing == "```")
        .then(|| lines[1..lines.len() - 1].join("\n"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GutterStyle {
    /// `N<TAB>`, from read rows.
    Read,
    /// `N:` for matches and `N-` for context, from grep rows.
    Grep,
}

impl GutterStyle {
    const fn label(self) -> &'static str {
        match self {
            Self::Read => "line numbers (N<TAB>)",
            Self::Grep => "line numbers (N: or N-)",
        }
    }
}

/// The number, style and content of a row copied with its gutter.
fn gutter(line: &str) -> Option<(usize, GutterStyle, &str)> {
    let (number, mark, content) = split_row(line)?;
    let style = match mark {
        RowMark::Read => GutterStyle::Read,
        RowMark::Match | RowMark::Context => GutterStyle::Grep,
    };
    Some((number, style, content))
}

/// Text without the gutters of copied rows.
struct Stripped {
    text: String,
    style: GutterStyle,
    /// 1-based line the first copied row came from.
    base: usize,
    confirm_line: Option<usize>,
}

/// `text` without its gutters, when every non-blank line starts with one of
/// a single style and the numbers count up by one from line to line, as the
/// rows they came from did.
///
/// A row of an empty line may have lost its tab. A grep gutter on a single
/// line is much like text (`12:30`), so it counts only where the match
/// starts on line `N`.
fn strip_gutters(text: &str, line_count: usize) -> Option<Stripped> {
    let (body, trailing) = split_final_break(text);
    let lines = body.split('\n').collect::<Vec<_>>();
    let (base, style) = lines.iter().enumerate().find_map(|(index, line)| {
        let (number, style, _) = gutter(line)?;
        Some((number.checked_sub(index)?, style))
    })?;
    if base == 0 || base + lines.len() - 1 > line_count {
        return None;
    }
    let mut gutters = 0;
    let mut stripped = Vec::with_capacity(lines.len());
    for (index, line) in lines.iter().enumerate() {
        if line.trim().is_empty() {
            stripped.push("");
            continue;
        }
        match gutter(line) {
            Some((number, line_style, content))
                if number == base + index && line_style == style =>
            {
                gutters += 1;
                stripped.push(content);
            }
            _ if line.trim() == (base + index).to_string() => stripped.push(""),
            _ => return None,
        }
    }
    Some(Stripped {
        text: stripped.join("\n") + trailing,
        style,
        base,
        confirm_line: (style == GutterStyle::Grep && gutters == 1).then_some(base),
    })
}

enum NewGutters {
    None,
    Stripped(String),
    Partial,
}

/// `new_string` without gutters of `style` numbered from `base`, the line
/// `old_string`'s rows start on; numbers from elsewhere are text, such as a
/// tab-separated column. Later numbers need not count up, since inserted
/// lines have none to copy.
fn strip_new_gutters(text: &str, style: GutterStyle, base: usize) -> NewGutters {
    let (body, trailing) = split_final_break(text);
    let (mut with, mut without) = (0, 0);
    let mut stripped = Vec::new();
    for line in body.split('\n') {
        match gutter(line) {
            _ if line.trim().is_empty() => stripped.push(""),
            Some((number, line_style, _)) if with == 0 && (number, line_style) != (base, style) => {
                return NewGutters::None;
            }
            Some((_, line_style, content)) if line_style == style => {
                with += 1;
                stripped.push(content);
            }
            // A row of an empty line that lost its tab.
            _ if line.trim().bytes().all(|byte| byte.is_ascii_digit()) => stripped.push(""),
            _ => {
                without += 1;
                stripped.push(line);
            }
        }
    }
    match (with, without) {
        (0, _) => NewGutters::None,
        (_, 0) => NewGutters::Stripped(stripped.join("\n") + trailing),
        _ => NewGutters::Partial,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gutters_must_count_up_from_a_line_of_the_file() {
        let stripped = strip_gutters("10\ta\n11\tb", 20).unwrap();
        assert_eq!(stripped.text, "a\nb");
        assert_eq!(stripped.style, GutterStyle::Read);
        assert_eq!(stripped.confirm_line, None);
        let stripped = strip_gutters("4\tx\n5\n6\ty\n", 20).unwrap();
        assert_eq!(stripped.text, "x\n\ny\n");
        assert!(strip_gutters("10\ta\n9\tb", 20).is_none());
        assert!(strip_gutters("10\ta\n12\tb", 20).is_none());
        assert!(strip_gutters("10\ta\nplain", 20).is_none());
        assert!(strip_gutters("10\ta\n11:b", 20).is_none());
        assert!(strip_gutters("30\tx", 20).is_none());
        assert!(strip_gutters(" 7\tx", 20).is_none());
        assert_eq!(strip_gutters("7:x", 20).unwrap().confirm_line, Some(7));
        assert_eq!(strip_gutters("7\tx", 20).unwrap().confirm_line, None);
    }
}
