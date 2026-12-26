// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Live-session model inventory. Discovery never owns or replaces an engine.

use super::{SessionController, SessionUpdate};
use crate::runtime::config;
use mimir_plugin::session_control::{self as api, SessionError};

const UNAVAILABLE: &str =
    "Selected model is unavailable. Refresh models, then retry or select a replacement.";

fn inventory(
    controller: &SessionController,
    settings: &crate::session::SessionConfig,
    providers: Vec<config::ProviderChoice>,
) -> Vec<config::ProviderChoice> {
    let (credentials, _) = controller.runtime.config_store().load_auth();
    usable_choices(settings, providers, &credentials)
}

/// Visible, authenticated choices for pickers. This is local inventory and
/// credential state only: no endpoint is probed, so it is safe on async workers.
pub(super) fn usable_choices(
    settings: &crate::session::SessionConfig,
    providers: Vec<config::ProviderChoice>,
    credentials: &std::collections::HashMap<String, mimir_provider::registry::ProviderCredential>,
) -> Vec<config::ProviderChoice> {
    let rows = crate::llm::connection::authenticated_model_rows(settings, credentials)
        .into_iter()
        .map(|row| (row.provider_id, row.model_id))
        .collect::<std::collections::HashSet<_>>();
    providers
        .into_iter()
        .filter_map(|mut provider| {
            provider.models.retain(|model| {
                !model.id.trim().is_empty()
                    && !crate::llm::connection::model_is_hidden(settings, &provider.id, &model.id)
                    && rows.contains(&(provider.id.clone(), model.id.clone()))
            });
            (!provider.models.is_empty()).then_some(provider)
        })
        .collect()
}

pub(super) fn wire_choices(providers: Vec<config::ProviderChoice>) -> Vec<api::ProviderChoice> {
    providers
        .into_iter()
        .map(|provider| api::ProviderChoice {
            id: provider.id,
            name: provider.name,
            models: provider
                .models
                .into_iter()
                .map(|model| api::ModelChoice {
                    id: model.id,
                    name: model.name,
                    api_model: model.api_model,
                    context_window: model.context_window,
                    max_output_tokens: model.max_output_tokens,
                    supports_images: model.supports_images,
                    default_reasoning: model.default_reasoning.map(|effort| effort.as_str().into()),
                    preserve_thinking: model.preserve_thinking,
                    reasoning: if model.reasoning.is_empty() {
                        api::ReasoningControl::Unsupported
                    } else {
                        api::ReasoningControl::Levels(
                            model
                                .reasoning
                                .iter()
                                .map(|effort| effort.as_str().into())
                                .collect(),
                        )
                    },
                })
                .collect(),
        })
        .collect()
}

impl SessionController {
    pub(super) async fn execution_models_are_stale(&self) -> bool {
        self.host
            .lock()
            .await
            .as_ref()
            .and_then(|host| host.session().agent())
            .is_some_and(|agent| !agent.execution_models_are_current())
    }

    pub(super) async fn models(&self) -> Result<Vec<api::ProviderChoice>, SessionError> {
        let _serialized = self.host_operation.lock().await;
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()
            .map_err(|_| SessionError::Closed)?;
        let settings = self.configuration().settings;
        let providers = config::provider_choices(&settings);
        Ok(wire_choices(inventory(self, &settings, providers)))
    }

    pub(super) async fn refresh_models(&self) -> Result<Vec<api::ProviderChoice>, SessionError> {
        let _serialized = self.host_operation.lock().await;
        self.lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned")
            .ensure_active()
            .map_err(|_| SessionError::Closed)?;
        let mut next = self.configuration();
        let store = self.runtime.config_store();
        let cancellation = tokio_util::sync::CancellationToken::new();
        let snapshot = store
            .refresh_models_dev_catalog(&cancellation)
            .await
            .map_err(|_| {
                SessionError::Failed(
                    "Model discovery refresh failed; previous choices retained.".into(),
                )
            })?;
        let (loaded, warnings) = if let Some(snapshot) = snapshot {
            store.load_settings_with_snapshot(
                &self.cwd,
                next.settings.project_trusted_now(),
                &snapshot,
            )
        } else {
            store.load_settings_with_project(&self.cwd, next.settings.project_trusted_now())
        };
        if !warnings.is_empty() {
            return Err(SessionError::Failed(
                "Model settings could not be refreshed; previous choices retained.".into(),
            ));
        }
        // Reload only inventory policy/metadata. Effective project trust, prompts,
        // tools, launch context and the exact request override remain unchanged.
        next.settings.custom_providers = loaded.custom_providers;
        next.settings.hidden_models = loaded.hidden_models;
        next.settings.default_thinking_effort = loaded.thinking_effort;
        self.runtime
            .refresh_studio_catalog_or_omit(&mut next.settings)
            .await;
        tokio::time::timeout(
            std::time::Duration::from_secs(15),
            next.settings.model_catalog.0.refresh_discovery(),
        )
        .await
        .map_err(|_| {
            SessionError::Failed(
                "Model discovery refresh timed out; previous choices retained.".into(),
            )
        })?
        .map_err(|_| {
            SessionError::Failed(
                "Model discovery refresh failed; previous choices retained.".into(),
            )
        })?;
        let execution_stale = self.execution_models_are_stale().await;
        let lifecycle = self
            .lifecycle
            .lock()
            .expect("session lifecycle mutex poisoned");
        lifecycle
            .ensure_active()
            .map_err(|_| SessionError::Closed)?;
        if execution_stale {
            // The existing agent retains its primary factory/metadata pin through
            // tool continuation. Re-resolve only at the next native boundary.
            self.refresh_capabilities();
        }
        next.providers = config::provider_choices(&next.settings);
        next.reconcile_preservation();
        // Discovery may explain a withdrawal but never implicitly retries a
        // previously unavailable selection, even if it has reappeared.
        let inventory = inventory(self, &next.settings, next.providers.clone());
        if let Some((provider, model)) = next
            .selected
            .provider
            .as_ref()
            .zip(next.selected.model.as_ref())
            && !inventory.iter().any(|choice| {
                &choice.id == provider && choice.models.iter().any(|choice| &choice.id == model)
            })
        {
            next.unavailable = Some(UNAVAILABLE.into());
        }
        let choices = wire_choices(inventory);
        let mut pending = self
            .config_pending
            .lock()
            .expect("session pending config mutex poisoned");
        let mut current = self.config.lock().expect("session config mutex poisoned");
        if pending.is_some() || next.settings != current.settings {
            *pending = Some(next);
        } else {
            *current = next;
        }
        drop(current);
        drop(pending);
        drop(lifecycle);
        self.publish_update(SessionUpdate::State);
        Ok(choices)
    }
}
