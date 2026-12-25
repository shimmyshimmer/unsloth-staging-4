// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_plugin_sdk::{json, tool};
use serde_json::json;

#[test]
fn text_result_has_the_plain_output_defaults() {
    let result = tool::text("Hello");
    assert_eq!(result.content, "Hello");
    assert!(!result.is_error);
    assert!(result.model_content.is_none());
    assert!(result.metadata.is_none());
    assert!(result.presentation.is_none());
    assert!(result.display_content.is_empty());
    assert!(result.model_guidance.is_none());
    assert_eq!(
        json::decode(result.output_profile).unwrap(),
        json!({"profile": "generic"})
    );
    assert_eq!(
        serde_json::to_value(result.retry_policy).unwrap(),
        json!("retryable")
    );
}

#[test]
fn presentation_helper_builds_a_full_row_of_the_given_kind() {
    let row = tool::presentation("Review Bot", tool::ToolDisplayKind::Agent);
    assert_eq!(row.title, "Review Bot");
    assert!(matches!(row.display_kind, tool::ToolDisplayKind::Agent));
    assert!(matches!(row.preview, tool::ToolPreviewPolicy::Full));
    assert!(row.subagent.is_none() && row.running_title.is_none() && !row.quiet);
}
