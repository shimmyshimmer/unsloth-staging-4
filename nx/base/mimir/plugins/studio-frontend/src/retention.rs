// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Conversation retention, deliberately independent of model/request protection.
//! Native supplies an idle generation; callers never derive it from transcript silence.

pub const RETENTION_NS: u64 = 30 * 60 * 1_000_000_000;

#[derive(Default)]
pub struct Retention {
    eligible: Option<(u64, u64)>,
}

impl Retention {
    /// Any view/admission interrupts the continuous interval immediately, even if
    /// a view opens and closes between maintenance ticks.
    pub fn interrupt(&mut self) {
        self.eligible = None;
    }

    /// Called only for an unviewed, unretained owner. `idle_epoch` is absent while
    /// any authoritative native exclusion is busy. A changed generation also resets
    /// elapsed time, including busy->idle work that occurred entirely between
    /// observations. Returns only a candidate: native must atomically recheck the
    /// epoch and close the owning attachment.
    pub fn observe(&mut self, now: u64, idle_epoch: Option<u64>) -> Option<u64> {
        let Some(epoch) = idle_epoch else {
            self.interrupt();
            return None;
        };
        let (since, previous) = *self.eligible.get_or_insert((now, epoch));
        if previous != epoch || now < since {
            self.eligible = Some((now, epoch));
            return None;
        }
        (now - since >= RETENTION_NS).then_some(epoch)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transient_busy_work_between_ticks_and_transient_view_reset() {
        let mut retention = Retention::default();
        retention.observe(0, Some(1));
        assert_eq!(retention.observe(RETENTION_NS, Some(2)), None);
        retention.interrupt(); // view arrived and left between observations
        assert_eq!(retention.observe(RETENTION_NS * 2, Some(2)), None);
        assert_eq!(retention.observe(RETENTION_NS * 3, Some(2)), Some(2));
    }
}
