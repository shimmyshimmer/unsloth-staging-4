// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Read-only, caller-bounded context selection for independent inference.
//!
//! Selection runs on the already projected (and therefore compacted) active
//! branch. It neither assembles the main agent contract nor changes its history.

use std::{collections::HashSet, io, ops::Range};

use mimir_types::{ContentBlock, Message, MessageContent};

/// Hard admission limits, not defaults imposed on plugin authors.
pub const MAX_CONTEXT_MESSAGES: u32 = 4096;
pub const MAX_CONTEXT_BYTES: u32 = 4 * 1024 * 1024;

/// Select the newest complete messages subject to both explicit limits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContextSelection {
    pub max_messages: u32,
    /// Sum of individually JSON-encoded message sizes, not tokens or WIT bytes.
    pub max_bytes: u32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SelectedContext {
    pub messages: Vec<Message>,
    /// Complete messages excluded by the requested count or byte budget.
    pub omitted_messages: u64,
    /// Orphaned results and unfinished or malformed tool exchanges.
    pub incomplete_messages: u64,
    pub bytes: u64,
}

/// Select a bounded suffix without cloning the entire conversation.
///
/// A tool-calling assistant and its results are indivisible. If the next older
/// group does not fit, selection stops rather than skipping it to fill the
/// budget with less recent content. Incomplete exchanges are never returned.
/// Either zero limit requests no messages. Only selected messages are cloned.
///
/// # Errors
/// Returns an error for limits above the host maximum or unencodable messages.
pub fn select_context_messages(
    messages: &[Message],
    selection: ContextSelection,
) -> Result<SelectedContext, String> {
    if selection.max_messages > MAX_CONTEXT_MESSAGES || selection.max_bytes > MAX_CONTEXT_BYTES {
        return Err(format!(
            "context selection exceeds host limits ({MAX_CONTEXT_MESSAGES} messages, {MAX_CONTEXT_BYTES} bytes)"
        ));
    }
    let (groups, incomplete_messages) = complete_groups(messages);
    let mut selected = Vec::new();
    let mut count = 0_usize;
    let mut bytes = 0_usize;
    for group in groups.into_iter().rev() {
        if group.len() > selection.max_messages as usize - count {
            break;
        }
        let remaining = selection.max_bytes as usize - bytes;
        let mut group_bytes = 0;
        let mut fits = true;
        for message in &messages[group.clone()] {
            let Some(size) = encoded_size(message, remaining - group_bytes)? else {
                fits = false;
                break;
            };
            group_bytes += size;
        }
        if !fits {
            break;
        }
        count += group.len();
        bytes += group_bytes;
        selected.push(group);
    }
    let omitted_messages = messages.len() - incomplete_messages - count;
    Ok(SelectedContext {
        messages: selected
            .into_iter()
            .rev()
            .flat_map(|group| messages[group].iter().cloned())
            .collect(),
        omitted_messages: omitted_messages as u64,
        incomplete_messages: incomplete_messages as u64,
        bytes: bytes as u64,
    })
}

fn complete_groups(messages: &[Message]) -> (Vec<Range<usize>>, usize) {
    let mut groups = Vec::new();
    let mut incomplete = 0;
    let mut cursor = 0;
    while cursor < messages.len() {
        let start = cursor;
        cursor += 1;
        if matches!(messages[start], Message::ToolResult(_)) {
            incomplete += 1;
            continue;
        }
        let mut pending = HashSet::new();
        let mut valid = true;
        if let Message::Assistant(assistant) = &messages[start]
            && let MessageContent::Blocks(blocks) = &assistant.content
        {
            for block in blocks {
                if let ContentBlock::ToolCall { id, .. } = block {
                    valid &= pending.insert(id.as_str());
                }
            }
        }
        if pending.is_empty() {
            groups.push(start..cursor);
            continue;
        }
        while let Some(Message::ToolResult(result)) = messages.get(cursor) {
            cursor += 1;
            valid &= pending.remove(result.tool_call_id.as_str());
        }
        if valid && pending.is_empty() {
            groups.push(start..cursor);
        } else {
            incomplete += cursor - start;
        }
    }
    (groups, incomplete)
}

/// Stop encoding as soon as the remaining budget is exceeded. A large image or
/// tool result must not require allocating another unbounded serialized copy.
fn encoded_size(message: &Message, limit: usize) -> Result<Option<usize>, String> {
    struct Counter {
        bytes: usize,
        limit: usize,
        exceeded: bool,
    }
    impl io::Write for Counter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            if buffer.len() > self.limit - self.bytes {
                self.exceeded = true;
                return Err(io::Error::other("context byte budget exceeded"));
            }
            self.bytes += buffer.len();
            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter {
        bytes: 0,
        limit,
        exceeded: false,
    };
    match serde_json::to_writer(&mut counter, message) {
        Ok(()) => Ok(Some(counter.bytes)),
        Err(_) if counter.exceeded => Ok(None),
        Err(error) => Err(format!("cannot encode context message: {error}")),
    }
}
