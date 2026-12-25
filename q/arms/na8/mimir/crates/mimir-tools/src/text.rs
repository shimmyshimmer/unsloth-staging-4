// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! File text split into lines that round-trip exactly.

/// Line terminator of one file line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LineEnding {
    /// The final line of a file without a trailing newline.
    None,
    Lf,
    Crlf,
}

impl LineEnding {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Lf => "\n",
            Self::Crlf => "\r\n",
        }
    }
}

/// File text split into lines.
///
/// A trailing newline terminates the last line; it does not create an extra
/// empty line. An empty file is one empty line so it can still be addressed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SplitText {
    pub(crate) lines: Vec<String>,
    pub(crate) endings: Vec<LineEnding>,
    pub(crate) bom: bool,
    /// Terminator used for lines the tool creates.
    pub(crate) newline: LineEnding,
}

/// Splits file text into lines, preserving each terminator and a BOM.
pub(crate) fn split_file_text(text: &str) -> SplitText {
    let (bom, body) = text
        .strip_prefix('\u{feff}')
        .map_or((false, text), |body| (true, body));
    let mut lines = Vec::new();
    let mut endings = Vec::new();
    let mut rest = body;
    while let Some(newline) = rest.find('\n') {
        let line = &rest[..newline];
        let (line, ending) = line
            .strip_suffix('\r')
            .map_or((line, LineEnding::Lf), |line| (line, LineEnding::Crlf));
        lines.push(line.to_string());
        endings.push(ending);
        rest = &rest[newline + 1..];
    }
    if !rest.is_empty() || lines.is_empty() {
        lines.push(rest.to_string());
        endings.push(LineEnding::None);
    }
    let crlf = endings.iter().filter(|e| **e == LineEnding::Crlf).count();
    let lf = endings.iter().filter(|e| **e == LineEnding::Lf).count();
    SplitText {
        lines,
        endings,
        bom,
        newline: if crlf > lf {
            LineEnding::Crlf
        } else {
            LineEnding::Lf
        },
    }
}
