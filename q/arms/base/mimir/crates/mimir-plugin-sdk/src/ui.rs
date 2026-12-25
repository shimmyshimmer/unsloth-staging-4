// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Shorthands for the scene values plugins build most often. They construct
//! ordinary `raw::tui_broker` values; the host still owns layout and rendering.

use crate::raw::tui_broker::{
    Align, Block, Callback, Column, ColumnWidth, Decoration, Emphasis, InputHandler, LayoutClass,
    Line, Scene, SizedScene, Span, Table, TableRow, Tone,
};

/// One plain span of `text` in `tone`.
#[must_use]
pub fn span(text: impl Into<String>, tone: Tone) -> Span {
    Span {
        text: text.into(),
        tone,
        emphasis: Emphasis::Plain,
        decoration: Decoration::empty(),
        link: None,
    }
}

/// `text` as the span list that labels, lines and paragraphs take.
#[must_use]
pub fn text(text: impl Into<String>, tone: Tone) -> Vec<Span> {
    vec![span(text, tone)]
}

/// A line without a callback.
#[must_use]
pub fn line(spans: Vec<Span>) -> Block<'static> {
    Block::Line(Line {
        spans,
        callback: None,
    })
}

/// A wrapped paragraph of `text` in `tone`.
#[must_use]
pub fn paragraph(text: impl Into<String>, tone: Tone) -> Block<'static> {
    Block::Paragraph(self::text(text, tone))
}

/// `left` and `right` on one row: `left` fills and is clipped first, `right`
/// keeps its width at the end.
#[must_use]
pub fn aligned(left: Vec<Span>, right: Vec<Span>) -> Block<'static> {
    Block::Table(Table {
        columns: vec![
            Column {
                width: ColumnWidth::Fill,
                align: Align::Start,
            },
            Column {
                width: ColumnWidth::Fit,
                align: Align::End,
            },
        ],
        rows: vec![TableRow {
            cells: vec![left, right],
            callback: None,
        }],
    })
}

/// An enabled callback that can take focus.
#[must_use]
pub fn focusable(handler: &InputHandler) -> Callback<'_> {
    Callback {
        handler,
        enabled: true,
        focusable: true,
    }
}

/// `scene` for every layout class: the host falls back to `wide`.
#[must_use]
pub fn wide(scene: Scene<'_>) -> Vec<SizedScene<'_>> {
    vec![SizedScene {
        layout: LayoutClass::Wide,
        scene,
    }]
}
