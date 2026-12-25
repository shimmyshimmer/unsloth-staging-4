// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Coalesced plugin status notices delivered at a session's model boundaries.
//!
//! One queue belongs to each logical session. The root agent claims every
//! pending notice at its next model boundary, together with background subagent
//! completions. A wake notice also signals the session's boundary signal, so a
//! `wait_for_updates` call returns and an idle session starts a delivery run.
//!
//! The host also posts a plugin's carrier failures and restarts on its behalf,
//! keyed `plugin-status:<plugin>`, to the sessions that plugin serves.

use std::sync::{Arc, Mutex, Weak};

use mimir_plugin::{PluginRestart, PluginStatus};
use mimir_types::text::truncate_end_with_marker;

use super::session_registry::LiveSessions;

const MAX_KEYS_PER_PLUGIN: usize = 32;
const MAX_KEY_CHARS: usize = 120;
const MAX_TITLE_CHARS: usize = 120;
const MAX_BODY_BYTES: usize = 4 * 1024;

/// A notice as posted by a plugin, before attribution to its id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PluginNotice {
    /// The posting plugin's display name.
    pub(crate) name: String,
    pub(crate) key: String,
    pub(crate) title: String,
    pub(crate) body: String,
    pub(crate) wake: bool,
}

/// Undelivered notices keyed by `(plugin, key)`; a newer notice replaces an older one.
#[derive(Debug, Clone)]
pub(crate) struct SessionNotices {
    pending: Arc<Mutex<Vec<mimir_types::PluginNotice>>>,
    boundary: mimir_tools::BoundarySignal,
}

impl SessionNotices {
    pub(crate) fn new(boundary: mimir_tools::BoundarySignal) -> Self {
        Self {
            pending: Arc::default(),
            boundary,
        }
    }

    /// Queues `plugin`'s notice and returns whether it asks to wake the session.
    ///
    /// # Errors
    /// Returns an error when the notice exceeds its limits.
    pub(crate) fn post(&self, plugin: &str, notice: PluginNotice) -> Result<bool, String> {
        validate(&notice)?;
        let PluginNotice {
            name,
            key,
            title,
            body,
            wake,
        } = notice;
        {
            let mut pending = self.pending.lock().expect("plugin notice mutex poisoned");
            let existing = pending
                .iter_mut()
                .find(|entry| entry.plugin == plugin && entry.key == key);
            if let Some(entry) = existing {
                entry.name = name;
                entry.title = title;
                entry.body = body;
                entry.wake = wake;
            } else {
                if pending
                    .iter()
                    .filter(|entry| entry.plugin == plugin)
                    .count()
                    >= MAX_KEYS_PER_PLUGIN
                {
                    return Err(format!(
                        "plugin already has {MAX_KEYS_PER_PLUGIN} undelivered notices in this session; reuse a key"
                    ));
                }
                pending.push(mimir_types::PluginNotice {
                    plugin: plugin.to_string(),
                    name,
                    key,
                    title,
                    body,
                    wake,
                });
            }
        }
        if wake {
            self.boundary
                .signal(mimir_tools::BoundaryUpdate::PluginNotice);
        }
        Ok(wake)
    }

    /// Claims every pending notice for one delivery.
    pub(crate) fn take(&self) -> Vec<mimir_types::PluginNotice> {
        std::mem::take(&mut *self.pending.lock().expect("plugin notice mutex poisoned"))
    }

    /// Counts pending notices that asked to wake the session.
    pub(crate) fn waking(&self) -> usize {
        self.pending
            .lock()
            .expect("plugin notice mutex poisoned")
            .iter()
            .filter(|entry| entry.wake)
            .count()
    }

    /// Resolves once a wake notice is pending.
    pub(crate) async fn wake_pending(&self) {
        loop {
            let observed = self.boundary.generation();
            if self.waking() > 0 {
                return;
            }
            self.boundary.changed_after(observed).await;
        }
    }
}

/// Reports the carrier failures and restarts of one composition root's plugins
/// as non-wake `plugin-status:<plugin>` notices. A session root serves only
/// `session`. The process root (`None`) is one shared mount behind every
/// session, so each live session hears about it.
pub(crate) fn plugin_status_sink(
    sessions: Weak<LiveSessions>,
    session: Option<String>,
) -> mimir_plugin::PluginStatusSink {
    Arc::new(move |status| {
        let Some(sessions) = sessions.upgrade() else {
            return;
        };
        let (plugin, notice) = plugin_status_notice(&status);
        let controllers = match &session {
            Some(id) => sessions
                .current(id)
                .ok()
                .and_then(|controller| controller.upgrade())
                .into_iter()
                .collect(),
            None => sessions.live(),
        };
        for controller in controllers {
            if let Err(error) = controller.notify(&plugin, notice.clone()) {
                tracing::debug!(
                    target: "mimir_plugin",
                    plugin = %plugin,
                    %error,
                    "plugin status notice was not queued"
                );
            }
        }
    })
}

/// What a session loses while a plugin is down.
const UNAVAILABLE: &str = "until then its tools, commands and panels are unavailable";

/// The one notice describing `status`, attributed to the plugin it concerns.
fn plugin_status_notice(status: &PluginStatus) -> (String, PluginNotice) {
    let (plugin, title, body) = match status {
        PluginStatus::Failed {
            plugin_id, restart, ..
        } => {
            let cause = status
                .cause_summary()
                .filter(|cause| !cause.is_empty())
                .unwrap_or_else(|| "carrier failure".into());
            let (suffix, next) = match restart {
                Some(PluginRestart {
                    delay,
                    attempt,
                    limit,
                }) => (
                    format!("; restarting ({attempt}/{limit})"),
                    format!(
                        "Mimir restarts it in {} s; {UNAVAILABLE}.",
                        delay.as_secs().max(1)
                    ),
                ),
                None => (
                    String::new(),
                    format!("It stays stopped until plugins are reloaded; {UNAVAILABLE}."),
                ),
            };
            let prefix = format!("plugin {plugin_id} stopped: ");
            let budget =
                MAX_TITLE_CHARS.saturating_sub(prefix.chars().count() + suffix.chars().count());
            let title = format!(
                "{prefix}{}{suffix}",
                truncate_end_with_marker(&cause, budget, "…")
            );
            let body = format!("{next}\nCause: {cause}\nThe plugin log has the complete failure.");
            (plugin_id, title, body)
        }
        PluginStatus::Restarted { plugin_id } => (
            plugin_id,
            format!("plugin {plugin_id} restarted"),
            "Running again after a failure; retry work that failed while it was down.".to_string(),
        ),
    };
    (
        plugin.clone(),
        PluginNotice {
            name: plugin.clone(),
            key: format!("plugin-status:{plugin}"),
            title: truncate_end_with_marker(&title, MAX_TITLE_CHARS, "…"),
            body,
            wake: false,
        },
    )
}

fn validate(notice: &PluginNotice) -> Result<(), String> {
    if notice.key.trim().is_empty() || notice.key.chars().count() > MAX_KEY_CHARS {
        return Err(format!("notice key must be 1–{MAX_KEY_CHARS} characters"));
    }
    if notice.title.trim().is_empty() || notice.title.chars().count() > MAX_TITLE_CHARS {
        return Err(format!(
            "notice title must be 1–{MAX_TITLE_CHARS} characters"
        ));
    }
    if notice.body.len() > MAX_BODY_BYTES {
        return Err(format!("notice body exceeds {MAX_BODY_BYTES} bytes"));
    }
    Ok(())
}
