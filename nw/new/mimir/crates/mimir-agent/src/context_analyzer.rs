// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Context analyzer: token breakdown by category.

use mimir_types::{ContentBlock, Message, MessageContent, RequestTokenAnchor, ToolResultContent};

// The fallback estimator uses a chars/4 heuristic when provider usage is
// unavailable. Keep Mimir aligned so fallback estimates do not trigger
// compaction far earlier than provider-reported usage would.
const APPROX_CHARS_PER_TOKEN: u64 = 4;

// Provider image tokenization varies substantially. A fixed upper-biased estimate keeps context
// pressure useful without coupling the core analyzer to provider or model naming conventions.
const CONSERVATIVE_IMAGE_TOKENS: u64 = 8_192;

const CONTEXT_SAFETY_TOKENS: u64 = 4_096;

/// Reserve shared by request admission and proactive history checkpoints: a
/// sixteenth of the window, capped so windows from 64k up keep the full reserve.
/// New text held at most 6% of the window more than its estimate in real runs.
pub(crate) const fn context_safety_tokens(context_window: u64) -> u64 {
    let share = context_window / 16;
    if share < CONTEXT_SAFETY_TOKENS {
        share
    } else {
        CONTEXT_SAFETY_TOKENS
    }
}

/// Identity of the local estimator used by persisted request-token anchors.
pub const LOCAL_TOKEN_ACCOUNTING: &str = "mimir_chars4_digits1_images8192_v2";

// ─── Context analysis ────────────────────────────────────────────────────────

/// Token count breakdown of the current context.
#[derive(Debug, Clone, Default)]
pub struct ContextAnalysis {
    pub system_prompt_tokens: u64,
    pub tool_definitions_tokens: u64,
    pub conversation_history_tokens: u64,
    pub tool_results_tokens: u64,
    pub attachments_tokens: u64,
    pub total_tokens: u64,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct PromptTokenUsage {
    pub used_prompt_tokens: u64,
    pub confirmed_prompt_tokens: u64,
    pub estimated_tail_tokens: i64,
    pub provider_confirmed: bool,
}

/// Reconciles a fully assembled local prompt with a matching provider-confirmed boundary.
#[must_use]
pub fn reconcile_prompt_tokens(
    messages: &[Message],
    local_prompt_tokens: u64,
    provider_id: &str,
    model_id: &str,
) -> PromptTokenUsage {
    reconcile_prompt_tokens_from_anchor(
        messages,
        local_prompt_tokens,
        |anchor| anchor.local_prompt_tokens,
        |anchor| {
            anchor.provider_id.as_deref() == Some(provider_id)
                && anchor.model_id.as_deref() == Some(model_id)
                && anchor.local_accounting.as_deref() == Some(LOCAL_TOKEN_ACCOUNTING)
        },
    )
}

/// Reconciles a persisted message projection when its anchor has known local provenance.
#[must_use]
pub fn reconcile_projected_prompt_tokens(messages: &[Message]) -> PromptTokenUsage {
    let local_messages_tokens = analyze_context(None, None, messages).total_tokens;
    reconcile_prompt_tokens_from_anchor(
        messages,
        local_messages_tokens,
        |anchor| anchor.local_messages_tokens,
        |anchor| {
            anchor.provider_id.is_some()
                && anchor.model_id.is_some()
                && anchor.local_accounting.as_deref() == Some(LOCAL_TOKEN_ACCOUNTING)
        },
    )
}

fn reconcile_prompt_tokens_from_anchor(
    messages: &[Message],
    local_tokens: u64,
    anchor_tokens: impl FnOnce(&RequestTokenAnchor) -> u64,
    accepts_anchor: impl FnOnce(&RequestTokenAnchor) -> bool,
) -> PromptTokenUsage {
    let anchor = messages.iter().rev().find_map(|message| match message {
        Message::Assistant(assistant) => assistant.request_token_anchor.as_ref(),
        Message::User(_) | Message::System(_) | Message::ToolResult(_) => None,
    });
    let Some(anchor) = anchor.filter(|anchor| accepts_anchor(anchor)) else {
        return PromptTokenUsage {
            used_prompt_tokens: local_tokens,
            confirmed_prompt_tokens: 0,
            estimated_tail_tokens: i64::try_from(local_tokens).unwrap_or(i64::MAX),
            provider_confirmed: false,
        };
    };
    // Text denser than the estimate stays that dense: scale what changed since
    // by what the provider counted, so a page of numbers is not taken for half
    // its size.
    let counted = i128::from(anchor.confirmed_prompt_tokens);
    let estimated = i128::from(anchor.local_prompt_tokens);
    let mut delta = i128::from(local_tokens) - i128::from(anchor_tokens(anchor));
    let mut floor = 0;
    if estimated > 0 && counted > estimated {
        delta = delta.saturating_mul(counted) / estimated;
        floor = i128::from(local_tokens);
    }
    let used = (counted + delta).clamp(floor, i128::from(u64::MAX));
    PromptTokenUsage {
        used_prompt_tokens: u64::try_from(used).unwrap_or(u64::MAX),
        confirmed_prompt_tokens: anchor.confirmed_prompt_tokens,
        estimated_tail_tokens: i64::try_from(delta).unwrap_or(if delta < 0 {
            i64::MIN
        } else {
            i64::MAX
        }),
        provider_confirmed: true,
    }
}

// ─── Analysis ────────────────────────────────────────────────────────────────

/// Many tokenizers give every digit its own token, so a table of numbers or a
/// log has about two characters a token, not four.
pub(crate) fn estimate_tokens(text: &str) -> u64 {
    let digits = text.bytes().filter(u8::is_ascii_digit).count();
    let count = |bytes: usize| u64::try_from(bytes).unwrap_or(u64::MAX);
    count(text.len() - digits)
        .div_ceil(APPROX_CHARS_PER_TOKEN)
        .saturating_add(count(digits))
}

/// Analyze context window usage by category.
#[must_use]
pub fn analyze_context(
    system_prompt: Option<&str>,
    tool_defs_json: Option<&str>,
    messages: &[Message],
) -> ContextAnalysis {
    let system_prompt_tokens = system_prompt.map_or(0, estimate_tokens);
    let tool_definitions_tokens = tool_defs_json.map_or(0, estimate_tokens);

    let mut conversation_tokens: u64 = 0;
    let mut tool_result_tokens: u64 = 0;
    let mut attachment_tokens: u64 = 0;

    for msg in messages {
        if let Message::ToolResult(tool_result) = msg {
            let (tokens, attachments) = estimate_tool_result_tokens(&tool_result.content);
            tool_result_tokens = tool_result_tokens.saturating_add(tokens);
            attachment_tokens = attachment_tokens.saturating_add(attachments);
            continue;
        }

        let (message_tokens, attachments) = match msg.content() {
            Some(MessageContent::Text(text)) => (estimate_tokens(text), 0),
            Some(MessageContent::Blocks(blocks)) => estimate_content_blocks(blocks),
            None => (0, 0),
        };
        conversation_tokens = conversation_tokens.saturating_add(message_tokens);
        attachment_tokens = attachment_tokens.saturating_add(attachments);
    }

    let total = system_prompt_tokens
        .saturating_add(tool_definitions_tokens)
        .saturating_add(conversation_tokens)
        .saturating_add(tool_result_tokens)
        .saturating_add(attachment_tokens);

    ContextAnalysis {
        system_prompt_tokens,
        tool_definitions_tokens,
        conversation_history_tokens: conversation_tokens,
        tool_results_tokens: tool_result_tokens,
        attachments_tokens: attachment_tokens,
        total_tokens: total,
    }
}

fn estimate_tool_result_tokens(content: &ToolResultContent) -> (u64, u64) {
    match content {
        ToolResultContent::Text(text) => (estimate_tokens(text), 0),
        ToolResultContent::Blocks(blocks) => estimate_content_blocks(blocks),
    }
}

fn estimate_content_blocks(blocks: &[ContentBlock]) -> (u64, u64) {
    blocks.iter().fold((0u64, 0u64), |(text, images), block| {
        if matches!(block, ContentBlock::Image { .. }) {
            (text, images.saturating_add(CONSERVATIVE_IMAGE_TOKENS))
        } else {
            (
                text.saturating_add(estimate_content_block_tokens(block)),
                images,
            )
        }
    })
}

fn estimate_content_block_tokens(block: &ContentBlock) -> u64 {
    match block {
        ContentBlock::Text { text, .. } | ContentBlock::ModelContext { text } => {
            estimate_tokens(text)
        }
        ContentBlock::ToolCall { arguments, .. } => {
            estimate_tokens(&serde_json::to_string(arguments).unwrap_or_default())
        }
        ContentBlock::Thinking { thinking, .. } => estimate_tokens(thinking),
        _ => 10,
    }
}

// ─── Tests ───────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::history_compression::{checkpoint_input_pressure, keeps_half_output_room};

    #[test]
    fn every_digit_counts_as_a_token() {
        assert_eq!(estimate_tokens("four words of text.."), 5);
        // Tokenizers with one token a digit count 16.
        assert_eq!(estimate_tokens("2025-04-01,12.50"), 13);
    }

    #[test]
    fn text_denser_than_the_estimate_is_counted_as_dense() {
        // The provider counted twice the estimate: a page of numbers.
        let page = "7,".repeat(16_000);
        let mut answer = Message::assistant("read on");
        if let Message::Assistant(message) = &mut answer {
            message.request_token_anchor = Some(Box::new(RequestTokenAnchor {
                provider_id: Some("p".into()),
                model_id: Some("m".into()),
                local_accounting: Some(LOCAL_TOKEN_ACCOUNTING.into()),
                confirmed_prompt_tokens: 16_000,
                local_prompt_tokens: 8_000,
                local_messages_tokens: 6_000,
            }));
        }
        let messages = [answer, Message::tool_result("c", "read_file", page, false)];
        // 8,000 estimated tokens came since, which are 16,000: with the old
        // count of 24,000 the request went out and passed the 32k window.
        let used = |local| reconcile_prompt_tokens(&messages, local, "p", "m").used_prompt_tokens;
        assert_eq!(used(16_000), 32_000);
        // What a checkpoint takes away was dense too.
        assert_eq!(used(4_000), 8_000);
        assert_eq!(used(0), 0);
        assert!(checkpoint_input_pressure(used(16_000), 32_768));
    }

    #[test]
    fn small_windows_keep_room_for_work() {
        for (window, reserve) in [(0, 0), (4_096, 256), (8_192, 512), (32_768, 2_048)] {
            assert_eq!(context_safety_tokens(window), reserve);
        }
        for window in [65_536, 131_072, 1_048_576] {
            assert_eq!(context_safety_tokens(window), CONTEXT_SAFETY_TOKENS);
        }
        // A small window fills up until a reply of 1,024 tokens just fits.
        for (window, input) in [(8_192, 6_656), (16_384, 14_336), (32_768, 29_696)] {
            assert!(!checkpoint_input_pressure(input - 1, window));
            assert!(checkpoint_input_pressure(input, window));
        }
        // Pressure starts with the whole output room, and from half of it on
        // any saving counts.
        for (window, input) in [(8_192, 7_000), (32_768, 30_000), (131_072, 118_000)] {
            assert!(checkpoint_input_pressure(input, window));
            assert!(keeps_half_output_room(input, window));
            assert!(!keeps_half_output_room(input + window / 32, window));
        }
    }
}
