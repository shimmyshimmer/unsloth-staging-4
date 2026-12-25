// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::time::{Duration, Instant};

use mimir_tools::status_update::{StatusItem, StatusItemStatus};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ActiveTaskMetrics {
    pub(crate) task_index: usize,
    pub(crate) step: String,
    pub(crate) elapsed: Duration,
    pub(crate) input_tokens: u64,
    pub(crate) output_tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveTaskIdentity {
    task_index: usize,
    step: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ActiveTaskMeasurement {
    identity: ActiveTaskIdentity,
    started_at: Instant,
    input_token_baseline: u64,
    output_token_baseline: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StatusState {
    items: Vec<StatusItem>,
    parent_execution_active: bool,
    active_task: Option<ActiveTaskMeasurement>,
}

impl StatusState {
    pub fn from_items(items: Vec<StatusItem>) -> Self {
        Self {
            items,
            ..Self::default()
        }
    }

    pub fn set_items(&mut self, items: Vec<StatusItem>, input_tokens: u64, output_tokens: u64) {
        self.set_items_at(items, input_tokens, output_tokens, Instant::now());
    }

    fn set_items_at(
        &mut self,
        items: Vec<StatusItem>,
        input_tokens: u64,
        output_tokens: u64,
        now: Instant,
    ) {
        self.items = items;
        if self.parent_execution_active {
            self.refresh_active_task(input_tokens, output_tokens, now);
        } else {
            self.active_task = None;
        }
    }

    pub fn begin_parent_execution(&mut self, input_tokens: u64, output_tokens: u64) {
        self.begin_parent_execution_at(input_tokens, output_tokens, Instant::now());
    }

    fn begin_parent_execution_at(&mut self, input_tokens: u64, output_tokens: u64, now: Instant) {
        self.parent_execution_active = true;
        self.active_task = None;
        self.refresh_active_task(input_tokens, output_tokens, now);
    }

    pub fn end_parent_execution(&mut self) {
        self.parent_execution_active = false;
        self.active_task = None;
    }

    pub(crate) fn active_task_metrics(
        &self,
        input_tokens: u64,
        output_tokens: u64,
    ) -> Option<ActiveTaskMetrics> {
        self.active_task_metrics_at(input_tokens, output_tokens, Instant::now())
    }

    fn active_task_metrics_at(
        &self,
        input_tokens: u64,
        output_tokens: u64,
        now: Instant,
    ) -> Option<ActiveTaskMetrics> {
        let measurement = self.active_task.as_ref()?;
        Some(ActiveTaskMetrics {
            task_index: measurement.identity.task_index,
            step: measurement.identity.step.clone(),
            elapsed: now.saturating_duration_since(measurement.started_at),
            input_tokens: input_tokens.saturating_sub(measurement.input_token_baseline),
            output_tokens: output_tokens.saturating_sub(measurement.output_token_baseline),
        })
    }

    fn refresh_active_task(&mut self, input_tokens: u64, output_tokens: u64, now: Instant) {
        let identity = self.active_task_identity();
        if self.active_task.as_ref().map(|task| &task.identity) == identity.as_ref() {
            return;
        }
        self.active_task = identity.map(|identity| ActiveTaskMeasurement {
            identity,
            started_at: now,
            input_token_baseline: input_tokens,
            output_token_baseline: output_tokens,
        });
    }

    fn active_task_identity(&self) -> Option<ActiveTaskIdentity> {
        let mut active = self
            .items
            .iter()
            .enumerate()
            .filter(|(_, item)| item.status == StatusItemStatus::InProgress);
        let (index, item) = active.next()?;
        if active.next().is_some() {
            return None;
        }
        Some(ActiveTaskIdentity {
            task_index: index.saturating_add(1),
            step: item.step.clone(),
        })
    }

    pub fn items(&self) -> &[StatusItem] {
        &self.items
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn total_count(&self) -> usize {
        self.items.len()
    }

    pub fn visible_height(&self, max_height: u16) -> u16 {
        if self.is_empty() || max_height == 0 {
            return 0;
        }

        let desired = self.total_count().saturating_add(1);
        u16::try_from(desired).unwrap_or(u16::MAX).min(max_height)
    }
}
