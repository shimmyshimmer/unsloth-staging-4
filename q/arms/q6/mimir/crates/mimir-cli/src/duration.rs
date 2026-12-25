// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Human-readable elapsed and remaining durations, shared across CLI surfaces.

use std::{fmt::Write as _, time::Duration};

/// Whole seconds, promoting through minutes, hours, days, and weeks.
pub(crate) fn format_duration(duration: Duration) -> String {
    let mut remaining = duration.as_secs();
    let mut label = String::new();
    for (size, suffix) in [
        (604_800, "w"),
        (86_400, "d"),
        (3_600, "h"),
        (60, "m"),
        (1, "s"),
    ] {
        let value = remaining / size;
        remaining %= size;
        if label.is_empty() {
            if value > 0 || size == 1 {
                let _ = write!(label, "{value}{suffix}");
            }
        } else if suffix == "d" {
            let _ = write!(label, " {value}{suffix}");
        } else {
            let _ = write!(label, " {value:02}{suffix}");
        }
    }
    label
}

/// Live timers retain tenths below one minute without rounding into the next unit.
pub(crate) fn format_live_duration(duration: Duration) -> String {
    if duration.as_secs() < 60 {
        format!("{}.{}s", duration.as_secs(), duration.subsec_millis() / 100)
    } else {
        format_duration(duration)
    }
}

/// Shell timings retain milliseconds below one second.
pub(crate) fn format_tool_duration(duration: Duration) -> String {
    if duration.as_secs() == 0 {
        format!("{}ms", duration.as_millis())
    } else {
        format_live_duration(duration)
    }
}
