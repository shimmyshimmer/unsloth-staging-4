// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Background structural history preparation and checkpoint application.

mod evidence;
mod processor;

use crate::context_analyzer::ContextWindow;
pub(crate) use processor::{
    ActiveCheckpointContext, ActiveCut, CHECKPOINT_ISSUE_UPDATES_KEY, HistoryProcessor,
};

pub(crate) const CHECKPOINT_ISSUE_UPDATES: usize = 8;
pub(crate) const CHECKPOINT_ISSUE_UPDATE_CHARS: usize = 16_000;

pub(crate) fn bounded_issue_updates(authored: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let authored = authored
        .into_iter()
        .filter(|text| !text.trim().is_empty() && seen.insert(text.clone()))
        .collect::<Vec<_>>();
    let mut selected = authored
        .first()
        .into_iter()
        .cloned()
        .chain(
            authored
                .iter()
                .skip(1)
                .rev()
                .take(CHECKPOINT_ISSUE_UPDATES - 1)
                .rev()
                .cloned(),
        )
        .collect::<Vec<_>>();
    if selected.len() <= 1 {
        return selected
            .into_iter()
            .map(|text| mimir_types::text::take_chars(&text, CHECKPOINT_ISSUE_UPDATE_CHARS))
            .filter(|text| !text.is_empty())
            .collect();
    }

    let first =
        mimir_types::text::take_chars(&selected.remove(0), CHECKPOINT_ISSUE_UPDATE_CHARS / 2);
    let mut remaining = CHECKPOINT_ISSUE_UPDATE_CHARS.saturating_sub(first.chars().count());
    let mut recent = selected
        .into_iter()
        .rev()
        .filter_map(|text| {
            if remaining == 0 {
                return None;
            }
            let text = mimir_types::text::take_chars(&text, remaining);
            remaining = remaining.saturating_sub(text.chars().count());
            (!text.is_empty()).then_some(text)
        })
        .collect::<Vec<_>>();
    recent.reverse();
    std::iter::once(first)
        .filter(|text| !text.is_empty())
        .chain(recent)
        .collect()
}

/// Output room a turn keeps before history is checkpointed: three sixteenths
/// of the window up to this cap, and never less than a tenth of the usable
/// window. Below the trigger a request still gets this room plus the
/// admission safety budget as `max_tokens`.
const CHECKPOINT_OUTPUT_ROOM_CAP: u64 = 16_384;

/// A reply shorter than this cannot carry a tool call or an answer: an eighth
/// of the window, at most 1,024 tokens. A large window starts its checkpoint
/// long before, so there any reply goes out.
pub(crate) fn smallest_reply_tokens(window: impl Into<ContextWindow>) -> u64 {
    let window = window.into();
    if !window.is_small() && !window.measured {
        return 1;
    }
    (window.tokens / 8).min(1_024)
}

pub(crate) fn checkpoint_input_pressure(
    input_tokens: u64,
    window: impl Into<ContextWindow>,
) -> bool {
    // Reserve admission's safety budget before applying the proactive margin.
    // Otherwise small windows can fail admission before checkpoint pressure.
    let window = window.into();
    let usable = window
        .tokens
        .saturating_sub(crate::context_analyzer::context_safety_tokens(window));
    window.tokens > 0 && input_tokens >= usable.saturating_sub(checkpoint_output_room(window))
}

/// Whether a request that is under pressure still leaves half of the output
/// room. Below that a checkpoint is worth any saving. A large window waits for
/// that until nothing fits.
pub(crate) fn keeps_half_output_room(input_tokens: u64, window: impl Into<ContextWindow>) -> bool {
    let window = window.into();
    if !window.is_small() {
        return true;
    }
    input_tokens
        .saturating_add(crate::context_analyzer::context_safety_tokens(window))
        .saturating_add(checkpoint_output_room(window) / 2)
        < window.tokens
}

fn checkpoint_output_room(window: ContextWindow) -> u64 {
    // A small or measured window keeps history whole while the smallest useful
    // reply fits. Work that just fills the window needs what a checkpoint would
    // take out, and a longer reply goes on after the checkpoint that follows it.
    if window.is_small() || window.measured {
        return smallest_reply_tokens(window);
    }
    let usable = window
        .tokens
        .saturating_sub(crate::context_analyzer::context_safety_tokens(window));
    // A fixed tenth left about 2.9k of output in a 32k window and turns ended
    // at the output limit; a quarter left a checkpoint only a quarter of the
    // window of working room. DeepSeek's completions at 32k were 1.5k at the
    // 95th and 2.8k at the 99th percentile, so 6k at 32k covers them.
    let share = window.tokens / 16 * 3;
    share.min(CHECKPOINT_OUTPUT_ROOM_CAP).max(usable / 10)
}

/// Result of an idle manual history-compression request.
#[derive(Debug, Clone)]
pub enum HistoryCompressionOutcome {
    /// A hard checkpoint replaced the model projection.
    Applied {
        projection: std::sync::Arc<mimir_memory::SessionProjectionSnapshot>,
        used_prompt_tokens: u64,
    },
    /// No completed run exists beyond the latest applicable checkpoint.
    NoCompletedHistory,
    /// The session revision or active leaf changed while facts were prepared.
    SessionChanged,
    /// The shared execution clock could not grant useful checkpoint time.
    TimeUnavailable,
}

use mimir_types::Result;

use tokio_util::sync::CancellationToken;

use crate::Agent;

impl Agent {
    pub(crate) async fn compress_history_now(
        &self,
        cancel: &CancellationToken,
    ) -> Result<HistoryCompressionOutcome> {
        self.runtime
            .history_compression
            .process_manual(self, cancel)
            .await
    }

    /// Starts the model context over so `accepted_plan` is implemented in a
    /// fresh context: the model keeps only the plan. The transcript keeps
    /// everything. Call it while the agent is idle.
    ///
    /// # Errors
    ///
    /// Returns an error when the session store is unavailable or the
    /// checkpoint cannot be persisted.
    pub async fn start_fresh_context(
        &self,
        accepted_plan: &str,
    ) -> Result<HistoryCompressionOutcome> {
        self.runtime
            .history_compression
            .process_plan_handoff(self, accepted_plan)
            .await
    }
}
