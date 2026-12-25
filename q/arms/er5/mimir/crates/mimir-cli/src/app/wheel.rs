// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Mouse-wheel scrolling that stays precise for single notches and speeds up
//! for flings.

use std::time::{Duration, Instant};

/// A pause this long ends a fling; the next notch moves one row again.
const STREAK_GAP: Duration = Duration::from_millis(150);
/// Some terminals (Ghostty) report one notch as several events a few
/// milliseconds apart. Each scrolls a row, but they must not read as a fling.
const SAME_NOTCH: Duration = Duration::from_millis(6);
/// The recent intervals averaged into the fling speed.
const HISTORY: usize = 3;
const MAX_ROWS_PER_EVENT: f64 = 6.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Direction {
    Up,
    Down,
}

#[derive(Default)]
pub(super) struct WheelScroll {
    /// The previous event, including repeated reports of one notch.
    last_event: Option<(Direction, Instant)>,
    /// When the current notch began; fling speed is measured between notches.
    notch_at: Option<Instant>,
    intervals: Vec<Duration>,
    /// Fractional rows owed by the acceleration curve.
    carry: f64,
}

impl WheelScroll {
    /// Rows one wheel event received at `at` should scroll.
    pub(super) fn rows(&mut self, direction: Direction, at: Instant) -> u16 {
        let since_event = self
            .last_event
            .replace((direction, at))
            .filter(|(last, _)| *last == direction)
            .map(|(_, last)| at.saturating_duration_since(last));
        let (Some(since_event), Some(notch_at)) = (since_event, self.notch_at) else {
            return self.restart(at);
        };
        if since_event > STREAK_GAP {
            return self.restart(at);
        }
        if since_event < SAME_NOTCH {
            return 1;
        }
        self.notch_at = Some(at);
        if self.intervals.len() == HISTORY {
            self.intervals.remove(0);
        }
        self.intervals.push(at.saturating_duration_since(notch_at));
        let count = u32::try_from(self.intervals.len()).expect("bounded by HISTORY");
        let average = self.intervals.iter().sum::<Duration>() / count;
        // A notch every 100 ms is velocity 1. The curve stays near one row for
        // relaxed scrolling and bends up for tight bursts.
        let velocity = 0.1 / average.as_secs_f64();
        let multiplier = 0.8f64.mul_add((velocity / 3.0).exp() - 1.0, 1.0);
        self.carry += multiplier.min(MAX_ROWS_PER_EVENT);
        let rows = self.carry.trunc();
        self.carry -= rows;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "a whole number from 1 to MAX_ROWS_PER_EVENT"
        )]
        let rows = rows as u16;
        rows
    }

    fn restart(&mut self, at: Instant) -> u16 {
        self.notch_at = Some(at);
        self.intervals.clear();
        self.carry = 0.0;
        1
    }
}
