// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::{ProviderCacheHintPolicy, ProviderCapabilities};
use mimir_types::{MimirError, Result};
use std::{
    fmt::{self, Debug, Formatter},
    net::ToSocketAddrs,
    sync::Arc,
};

use super::auth::ResolvedAuth;

/// API wire format used by a provider or model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ApiFormat {
    /// Anthropic Messages API.
    AnthropicMessages,
    /// OpenAI Chat Completions `/chat/completions` API.
    OpenAiChatCompletions,
    /// OpenAI Responses API.
    OpenAiResponses,
    /// Responses API through ChatGPT OAuth.
    ChatGptResponses,
    /// Google Generative AI API.
    GoogleGenerativeAi,
}

/// Normalizes an OpenAI Chat Completions base URL to its `/v1` root. An
/// address without a scheme is plain HTTP when it names an IP or `localhost`.
///
/// # Errors
/// Returns a configuration error when `raw` is empty.
pub fn normalize_openai_chat_base_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(MimirError::Config("Base URL is required".to_string()));
    }

    let trimmed = trimmed.strip_suffix("/chat/completions").unwrap_or(trimmed);
    let scheme = if trimmed.contains("://") {
        ""
    } else {
        let authority = trimmed.split('/').next().unwrap_or(trimmed);
        let host = authority.split(':').next().unwrap_or(authority);
        let local = authority.starts_with('[')
            || host.eq_ignore_ascii_case("localhost")
            || host.parse::<std::net::Ipv4Addr>().is_ok();
        if local { "http://" } else { "https://" }
    };
    let root = if trimmed.ends_with("/v1") { "" } else { "/v1" };
    Ok(format!("{scheme}{trimmed}{root}"))
}

impl ApiFormat {
    /// Returns the config spelling for this API format.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AnthropicMessages => "anthropic-messages",
            Self::OpenAiChatCompletions => "openai-chat-completions",
            Self::OpenAiResponses => "openai-responses",

            Self::ChatGptResponses => "chatgpt-responses",
            Self::GoogleGenerativeAi => "google-generative-ai",
        }
    }

    /// Parses a config API format.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "anthropic-messages" => Some(Self::AnthropicMessages),
            "openai-chat-completions" => Some(Self::OpenAiChatCompletions),
            "openai-responses" => Some(Self::OpenAiResponses),

            "chatgpt-responses" => Some(Self::ChatGptResponses),
            "google-generative-ai" => Some(Self::GoogleGenerativeAi),
            _ => None,
        }
    }

    /// Returns the prompt-cache policy for this API format.
    #[must_use]
    pub const fn default_cache_hint_policy(self) -> ProviderCacheHintPolicy {
        match self {
            Self::AnthropicMessages => ProviderCacheHintPolicy::anthropic_messages(),
            Self::OpenAiResponses => ProviderCacheHintPolicy::openai_responses(),
            Self::ChatGptResponses => ProviderCacheHintPolicy::chatgpt_responses(),
            Self::OpenAiChatCompletions | Self::GoogleGenerativeAi => {
                ProviderCacheHintPolicy::disabled()
            }
        }
    }
}

/// Credential material accepted by a provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CredentialKind {
    /// Provider authenticates with an API key.
    ApiKey,
    /// Provider authenticates with OAuth access and refresh tokens.
    OAuth,
}

impl CredentialKind {
    /// Returns the config spelling for this credential kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ApiKey => "api_key",
            Self::OAuth => "oauth",
        }
    }

    /// Parses a config credential kind.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "api_key" => Some(Self::ApiKey),
            "oauth" => Some(Self::OAuth),
            _ => None,
        }
    }
}

/// Whether a provider may be used without credentials.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AuthRequirement {
    /// Credentials are required.
    Required,
    /// Credentials are used when available.
    Optional,
    /// No credentials are sent.
    None,
}

impl AuthRequirement {
    /// Returns the config spelling for this auth requirement.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Required => "required",
            Self::Optional => "optional",
            Self::None => "none",
        }
    }

    /// Parses a config auth requirement.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "required" => Some(Self::Required),
            "optional" => Some(Self::Optional),
            "none" => Some(Self::None),
            _ => None,
        }
    }
}

/// Provider header metadata.
#[derive(Clone, PartialEq, Eq)]
pub struct HeaderSpec {
    /// Header name.
    pub name: String,
    /// Header value.
    pub value: String,
}

impl Debug for HeaderSpec {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("HeaderSpec")
            .field("name", &self.name)
            .field("value", &"(...)")
            .finish()
    }
}

/// Canonical Mimir reasoning effort.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    /// Disable explicit provider reasoning when the model supports it.
    Off,
    /// Minimal effort reasoning.
    Minimal,
    /// Low effort reasoning.
    Low,
    /// Medium effort reasoning.
    Medium,
    /// High effort reasoning.
    High,
    /// Maximum effort reasoning.
    XHigh,
    /// Provider-native maximum reasoning above extra high.
    Max,
}

impl ReasoningEffort {
    const VALUES: [Self; 7] = [
        Self::Off,
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
        Self::Max,
    ];
}

/// Explicit provider value for a reasoning level.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ThinkingLevelValue {
    /// Use this provider label.
    Label(String),
    /// A numeric effort value; serialized as a JSON number, never a string.
    Number(serde_json::Number),
    /// A token budget for an endpoint with a native budget encoding.
    Budget(u32),
}

impl ThinkingLevelValue {
    /// Creates a provider label override.
    #[must_use]
    pub fn label(value: impl Into<String>) -> Self {
        Self::Label(value.into())
    }
}

/// Per-effort reasoning labels for a provider API.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ThinkingLevelMap {
    /// Provider label for disabled reasoning, when supported.
    pub off: Option<ThinkingLevelValue>,
    /// Provider label for minimal effort, when supported.
    pub minimal: Option<ThinkingLevelValue>,
    /// Provider label for low effort, when supported.
    pub low: Option<ThinkingLevelValue>,
    /// Provider label for medium effort, when supported.
    pub medium: Option<ThinkingLevelValue>,
    /// Provider label for high effort, when supported.
    pub high: Option<ThinkingLevelValue>,
    /// Provider label for maximum effort, when supported.
    pub xhigh: Option<ThinkingLevelValue>,
    /// Provider label for native maximum effort, when supported.
    pub max: Option<ThinkingLevelValue>,
}

impl ThinkingLevelMap {
    /// Creates a map from optional provider labels.
    #[must_use]
    pub fn new(
        off: Option<ThinkingLevelValue>,
        minimal: Option<ThinkingLevelValue>,
        low: Option<ThinkingLevelValue>,
        medium: Option<ThinkingLevelValue>,
        high: Option<ThinkingLevelValue>,
        xhigh: Option<ThinkingLevelValue>,
        max: Option<ThinkingLevelValue>,
    ) -> Self {
        Self {
            off,
            minimal,
            low,
            medium,
            high,
            xhigh,
            max,
        }
    }

    /// Creates a map where all provider labels match Mimir labels.
    #[must_use]
    pub fn canonical() -> Self {
        Self::new(
            None,
            Some(ThinkingLevelValue::label("minimal")),
            Some(ThinkingLevelValue::label("low")),
            Some(ThinkingLevelValue::label("medium")),
            Some(ThinkingLevelValue::label("high")),
            Some(ThinkingLevelValue::label("xhigh")),
            None,
        )
    }

    /// Creates a map from provider effort labels.
    #[must_use]
    pub fn from_effort_values<'value>(values: impl IntoIterator<Item = &'value str>) -> Self {
        let values = values
            .into_iter()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .collect::<Vec<_>>();
        Self::new(
            effort_value(&values, &["none", "off"]),
            effort_value(&values, &["minimal"]),
            effort_value(&values, &["low"]),
            effort_value(&values, &["medium"]),
            effort_value(&values, &["high"]),
            effort_value(&values, &["xhigh"]),
            effort_value(&values, &["max"]),
        )
    }

    /// Returns the exact declared effort value. Token budgets are separate controls.
    #[must_use]
    pub fn map(&self, effort: ReasoningEffort) -> Option<serde_json::Value> {
        match self.configured_value(effort)? {
            ThinkingLevelValue::Label(label) => Some(serde_json::Value::String(label.clone())),
            ThinkingLevelValue::Number(number) => Some(serde_json::Value::Number(number.clone())),
            ThinkingLevelValue::Budget(_) => None,
        }
    }

    /// Returns the exact declared token budget, without converting it to an effort label.
    #[must_use]
    pub fn budget(&self, effort: ReasoningEffort) -> Option<u32> {
        match self.configured_value(effort)? {
            ThinkingLevelValue::Budget(tokens) => Some(*tokens),
            _ => None,
        }
    }

    /// Returns whether this effort exposes a distinct, explicitly declared control.
    #[must_use]
    pub fn supports_effort(&self, effort: ReasoningEffort) -> bool {
        let Some(value) = self.configured_value(effort) else {
            return false;
        };
        !ReasoningEffort::VALUES
            .into_iter()
            .take_while(|candidate| *candidate != effort)
            .any(|candidate| self.configured_value(candidate) == Some(value))
    }

    fn configured_value(&self, effort: ReasoningEffort) -> Option<&ThinkingLevelValue> {
        match effort {
            ReasoningEffort::Off => self.off.as_ref(),
            ReasoningEffort::Minimal => self.minimal.as_ref(),
            ReasoningEffort::Low => self.low.as_ref(),
            ReasoningEffort::Medium => self.medium.as_ref(),
            ReasoningEffort::High => self.high.as_ref(),
            ReasoningEffort::XHigh => self.xhigh.as_ref(),
            ReasoningEffort::Max => self.max.as_ref(),
        }
    }
}

fn effort_value(values: &[&str], candidates: &[&str]) -> Option<ThinkingLevelValue> {
    candidates
        .iter()
        .find(|candidate| {
            values
                .iter()
                .any(|value| value.eq_ignore_ascii_case(candidate))
        })
        .map(|candidate| ThinkingLevelValue::label(*candidate))
}

/// A model supported by a provider.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    /// Provider-local model ID.
    pub id: String,
    /// Optional display name.
    pub name: Option<String>,
    /// Optional provider API model ID when this row is a catalog alias.
    pub api_model_id: Option<String>,
    /// Resolved catalog identity, independent of the upstream request ID.
    pub catalog_model_id: Option<String>,
    /// Optional API-format override.
    pub api_format: Option<ApiFormat>,
    /// Context window in tokens.
    pub context_window: Option<u64>,
    /// Whether the running server reported this window itself.
    pub context_window_measured: bool,
    /// Maximum output tokens.
    pub max_output_tokens: Option<u32>,
    /// Input modalities when declared by metadata or configuration.
    pub input_modalities: Option<Vec<String>>,
    /// Provider capabilities for this model.
    pub capabilities: ProviderCapabilities,
    /// Provider-specific thinking effort label map.
    pub thinking_level_map: Option<ThinkingLevelMap>,
    /// Whether this model uses a boolean provider thinking toggle.
    pub thinking_toggle: bool,
    /// Declared default for optional historical thinking preservation.
    pub preserve_thinking_default: Option<bool>,
    /// Static headers sent only when this model is selected.
    pub headers: Vec<HeaderSpec>,
    /// Static OpenAI-compatible request body parameters.
    pub body_params: serde_json::Map<String, serde_json::Value>,
}

impl ModelSpec {
    /// Creates a model spec with conservative default capabilities.
    #[must_use]
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            name: None,
            api_model_id: None,
            catalog_model_id: None,
            api_format: None,
            context_window: None,
            context_window_measured: false,
            max_output_tokens: None,
            input_modalities: None,
            capabilities: ProviderCapabilities {
                streaming: true,
                tool_use: true,
                vision: false,
                thinking: false,
                system_prompt: true,
                caching: false,
            },
            thinking_level_map: None,
            thinking_toggle: false,
            preserve_thinking_default: None,
            headers: Vec::new(),
            body_params: serde_json::Map::new(),
        }
    }

    /// Returns true when the model accepts image input.
    #[must_use]
    pub fn supports_image_input(&self) -> bool {
        self.capabilities.vision
    }

    /// Returns the configured maximum output tokens.
    #[must_use]
    pub const fn max_output_tokens(&self) -> Option<u32> {
        self.max_output_tokens
    }
}

/// A provider supported by the registry.
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderSpec {
    /// Stable provider ID.
    pub id: String,
    /// Human-readable provider name.
    pub name: String,
    /// Base URL used by the provider API.
    pub base_url: String,
    /// Provider-level API format.
    pub api_format: ApiFormat,
    /// Kind of credential accepted when authentication is enabled.
    pub credential_kind: CredentialKind,

    /// Authentication requirement.
    pub auth: AuthRequirement,
    /// Environment variables checked for credentials.
    pub env_keys: Vec<String>,
    /// Static headers sent with each request.
    pub headers: Vec<HeaderSpec>,
    /// Safe automatic prompt-cache hints for this provider.
    pub cache_hints: ProviderCacheHintPolicy,
    /// Whether `cache_hints` came from user config and must not follow API overrides.
    pub cache_hints_configured: bool,
    /// Default model ID.
    pub default_model: String,
    /// Known models. Catalog providers list thousands of models, and settings snapshots clone
    /// providers freely, so clones share the list; mutate it with `Arc::make_mut`.
    pub models: Arc<Vec<ModelSpec>>,
}

impl ProviderSpec {
    /// Try to read an API key from this provider's environment keys.
    #[must_use]
    pub fn api_key_from_env(&self) -> Option<String> {
        self.env_keys
            .iter()
            .filter(|key| !mimir_types::is_host_private_environment_key(key))
            .find_map(|key| {
                std::env::var(key)
                    .ok()
                    .map(|value| value.trim().to_string())
                    .filter(|value| !value.is_empty())
            })
    }

    /// Whether this provider requires authentication material.
    #[must_use]
    pub const fn requires_auth(&self) -> bool {
        matches!(self.auth, AuthRequirement::Required)
    }

    /// Whether this provider can be probed without credentials.
    #[must_use]
    pub fn is_reachable(&self) -> bool {
        if self.auth != AuthRequirement::None {
            return true;
        }
        let Some(host_port) = extract_host_port(&self.base_url) else {
            return false;
        };
        let addrs: Vec<std::net::SocketAddr> = match host_port.to_socket_addrs() {
            Ok(it) => it.collect(),
            Err(_) => return false,
        };
        addrs.into_iter().any(|addr| {
            std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_millis(200))
                .is_ok()
        })
    }

    /// Gets the provider-local model spec for a model ID.
    #[must_use]
    pub fn model(&self, model: &str) -> Option<&ModelSpec> {
        let model = self.canonical_model_id(model);
        self.models.iter().find(|entry| entry.id == model)
    }

    /// Gets the context window for a model.
    #[must_use]
    pub fn context_window(&self, model: &str) -> Option<u64> {
        self.model(model).and_then(|model| model.context_window)
    }

    /// Returns the cache policy for an effective model API format.
    #[must_use]
    pub fn effective_cache_hints(&self, api_format: ApiFormat) -> ProviderCacheHintPolicy {
        if self.cache_hints_configured
            || (self.cache_hints.enabled && api_format == self.api_format)
        {
            self.cache_hints
        } else {
            api_format.default_cache_hint_policy()
        }
    }

    fn canonical_model_id<'model>(&self, model: &'model str) -> &'model str {
        let Some((provider, model_id)) = model.split_once('/') else {
            return model;
        };
        if provider == self.id { model_id } else { model }
    }
}

/// Resolved provider/model metadata ready for adapter construction.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedModel {
    /// Stable provider ID.
    pub provider_id: String,
    /// Model metadata.
    pub model: ModelSpec,
    /// Effective API format.
    pub api_format: ApiFormat,
    /// Effective base URL.
    pub base_url: String,
    /// Resolved authentication material.
    pub auth: ResolvedAuth,
    /// Static request headers.
    pub headers: Vec<HeaderSpec>,
    /// Effective prompt-cache policy for this provider/model transport.
    pub cache_hints: ProviderCacheHintPolicy,
}

impl ResolvedModel {
    /// Returns the provider-local model ID.
    #[must_use]
    pub fn model_id(&self) -> &str {
        &self.model.id
    }

    /// Returns the provider API model ID used on the wire.
    #[must_use]
    pub fn api_model_id(&self) -> &str {
        self.model
            .api_model_id
            .as_deref()
            .unwrap_or(self.model.id.as_str())
    }

    /// Returns the stable provider ID.
    #[must_use]
    pub fn provider_id(&self) -> &str {
        &self.provider_id
    }

    /// Returns model capabilities.
    #[must_use]
    pub const fn capabilities(&self) -> ProviderCapabilities {
        self.model.capabilities
    }

    /// Returns the model context window when configured.
    #[must_use]
    pub const fn context_window(&self) -> Option<u64> {
        self.model.context_window
    }

    /// Returns the model maximum output tokens when configured.
    #[must_use]
    pub const fn max_output_tokens(&self) -> Option<u32> {
        self.model.max_output_tokens
    }

    /// Returns true when this model accepts image input.
    #[must_use]
    pub fn supports_image_input(&self) -> bool {
        self.model.supports_image_input()
    }
}

/// A flat row for model pickers.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelRow {
    /// Stable provider ID.
    pub provider_id: String,
    /// Human-readable provider name.
    pub provider_name: String,
    /// Provider-local model ID.
    pub model_id: String,
    /// Optional display name.
    pub model_name: Option<String>,
    /// Effective API format.
    pub api_format: ApiFormat,
    /// Whether this is the provider default.
    pub is_default: bool,
}

fn extract_host_port(api_base: &str) -> Option<String> {
    let trimmed = api_base
        .trim_start_matches("https://")
        .trim_start_matches("http://");
    let authority = trimmed.split('/').next()?;
    if authority.contains(':') {
        Some(authority.to_string())
    } else {
        let port = if api_base.starts_with("https://") {
            443
        } else {
            80
        };
        Some(format!("{authority}:{port}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_typed_address_becomes_the_v1_root() {
        for (typed, root) in [
            ("127.0.0.1:8080", "http://127.0.0.1:8080/v1"),
            ("localhost:8888/", "http://localhost:8888/v1"),
            ("[::1]:8080", "http://[::1]:8080/v1"),
            ("api.example.com", "https://api.example.com/v1"),
            (
                "http://127.0.0.1:8080/v1/chat/completions",
                "http://127.0.0.1:8080/v1",
            ),
            ("https://api.example.com/v1/", "https://api.example.com/v1"),
        ] {
            assert_eq!(normalize_openai_chat_base_url(typed).unwrap(), root);
        }
    }
}
