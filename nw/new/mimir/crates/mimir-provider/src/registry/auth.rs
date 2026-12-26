// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use crate::Auth;
use mimir_types::{MimirError, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fmt::{self, Debug, Formatter},
    hash::BuildHasher,
};

use super::spec::{ApiFormat, AuthRequirement, CredentialKind, ProviderSpec};

/// Resolved authentication material for an adapter.
#[derive(Clone, PartialEq, Eq)]
pub enum ResolvedAuth {
    /// API key sent with the provider's native API-key mechanism.
    ApiKey(String),
    /// Bearer token sent with an `Authorization` header.
    Bearer(String),
    /// OAuth access token plus provider-specific account metadata.
    OAuth {
        /// OAuth access token.
        access_token: String,
        /// ChatGPT account ID, when the provider needs it.
        account_id: Option<String>,
    },
    /// No authentication is sent.
    None,
}

impl Debug for ResolvedAuth {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::ApiKey(_) => f.write_str("ApiKey(...)"),
            Self::Bearer(_) => f.write_str("Bearer(...)"),
            Self::OAuth { account_id, .. } => f
                .debug_struct("OAuth")
                .field("access_token", &"(...)")
                .field("account_id", account_id)
                .finish(),
            Self::None => f.write_str("None"),
        }
    }
}

impl ResolvedAuth {
    pub(crate) fn adapter_auth(&self) -> Auth {
        match self {
            Self::ApiKey(key) => Auth::ApiKey(key.clone()),
            Self::Bearer(key) => Auth::Bearer(key.clone()),
            Self::OAuth { access_token, .. } => Auth::Bearer(access_token.clone()),
            Self::None => Auth::None,
        }
    }

    /// Returns the OAuth account ID associated with this auth material.
    #[must_use]
    pub fn account_id(&self) -> Option<&str> {
        match self {
            Self::OAuth { account_id, .. } => account_id.as_deref(),
            Self::ApiKey(_) | Self::Bearer(_) | Self::None => None,
        }
    }
}

/// API-key credential stored in `auth.json`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApiKeyCredential {
    key: String,
}

impl Debug for ApiKeyCredential {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("ApiKeyCredential")
            .field("key", &"(...)")
            .finish()
    }
}

impl ApiKeyCredential {
    /// Creates an API-key credential.
    #[must_use]
    pub fn new(key: impl Into<String>) -> Self {
        Self { key: key.into() }
    }

    /// Returns the API key.
    #[must_use]
    pub fn key(&self) -> &str {
        &self.key
    }
}

/// OAuth credential stored in `auth.json`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthCredential {
    access: String,
    refresh: String,
    expires: u64,
    #[serde(rename = "accountId", skip_serializing_if = "Option::is_none")]
    account_id: Option<String>,
}

impl Debug for OAuthCredential {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("OAuthCredential")
            .field("access", &"(...)")
            .field("refresh", &"(...)")
            .field("expires", &self.expires)
            .field("account_id", &self.account_id)
            .finish()
    }
}

impl OAuthCredential {
    /// Creates an OAuth credential.
    #[must_use]
    pub fn new(
        access: impl Into<String>,
        refresh: impl Into<String>,
        expires: u64,
        account_id: Option<String>,
    ) -> Self {
        Self {
            access: access.into(),
            refresh: refresh.into(),
            expires,
            account_id,
        }
    }

    /// Returns the OAuth access token.
    #[must_use]
    pub fn access(&self) -> &str {
        &self.access
    }

    /// Returns the OAuth refresh token.
    #[must_use]
    pub fn refresh(&self) -> &str {
        &self.refresh
    }

    /// Returns the expiry timestamp in Unix milliseconds.
    #[must_use]
    pub const fn expires(&self) -> u64 {
        self.expires
    }

    /// Returns provider-specific account metadata.
    #[must_use]
    pub fn account_id(&self) -> Option<&str> {
        self.account_id.as_deref()
    }
}

/// Credential stored for a provider in `auth.json`.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ProviderCredential {
    /// Provider API key.
    ApiKey(ApiKeyCredential),
    /// Provider OAuth credential.
    OAuth(OAuthCredential),
}

impl Debug for ProviderCredential {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::ApiKey(credential) => credential.fmt(f),
            Self::OAuth(credential) => credential.fmt(f),
        }
    }
}

impl ProviderCredential {
    /// Creates an API-key provider credential.
    #[must_use]
    pub fn api_key(key: impl Into<String>) -> Self {
        Self::ApiKey(ApiKeyCredential::new(key))
    }

    /// Creates an OAuth provider credential.
    #[must_use]
    pub fn oauth(
        access: impl Into<String>,
        refresh: impl Into<String>,
        expires: u64,
        account_id: Option<String>,
    ) -> Self {
        Self::OAuth(OAuthCredential::new(access, refresh, expires, account_id))
    }

    /// Returns true when this credential contains usable auth material.
    #[must_use]
    pub fn has_auth_material(&self) -> bool {
        match self {
            Self::ApiKey(credential) => !credential.key().trim().is_empty(),
            Self::OAuth(credential) => {
                !credential.access().trim().is_empty() && !credential.refresh().trim().is_empty()
            }
        }
    }
}

/// Authentication sources available to registry resolution.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct AuthStore {
    provider_credentials: HashMap<String, ProviderCredential>,
    use_environment: bool,
}

impl Debug for AuthStore {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("AuthStore")
            .field(
                "provider_credentials",
                &redacted_credential_names(&self.provider_credentials),
            )
            .field("use_environment", &self.use_environment)
            .finish()
    }
}

impl AuthStore {
    /// Creates an auth store that checks environment variables.
    #[must_use]
    pub fn environment() -> Self {
        Self {
            provider_credentials: HashMap::new(),
            use_environment: true,
        }
    }

    /// Creates an auth store from provider-id keyed `auth.json` credentials.
    #[must_use]
    pub fn with_credentials<S: BuildHasher>(
        credentials: &HashMap<String, ProviderCredential, S>,
    ) -> Self {
        Self {
            provider_credentials: credentials
                .iter()
                .filter(|(_, credential)| credential.has_auth_material())
                .map(|(provider, credential)| (provider.clone(), credential.clone()))
                .collect(),
            use_environment: true,
        }
    }

    /// Creates an auth store from provider-id keyed API keys.
    #[must_use]
    pub fn with_provider_keys<S: BuildHasher>(keys: &HashMap<String, String, S>) -> Self {
        Self {
            provider_credentials: keys
                .iter()
                .filter_map(|(provider, key)| {
                    let key = key.trim();
                    (!key.is_empty()).then(|| {
                        (
                            provider.clone(),
                            ProviderCredential::api_key(key.to_string()),
                        )
                    })
                })
                .collect(),
            use_environment: true,
        }
    }

    /// Creates an auth store that never supplies credentials.
    #[must_use]
    pub fn no_credentials() -> Self {
        Self {
            provider_credentials: HashMap::new(),
            use_environment: false,
        }
    }

    /// Adds or replaces a provider API key.
    pub fn insert_provider_key(&mut self, provider_id: impl Into<String>, key: impl Into<String>) {
        self.insert_provider_credential(provider_id, ProviderCredential::api_key(key));
    }

    /// Adds or replaces a provider credential.
    pub fn insert_provider_credential(
        &mut self,
        provider_id: impl Into<String>,
        credential: ProviderCredential,
    ) {
        if credential.has_auth_material() {
            self.provider_credentials
                .insert(provider_id.into(), credential);
        }
    }

    /// Returns true if the provider has a stored credential.
    #[must_use]
    pub fn has_provider_credential(&self, provider_id: &str) -> bool {
        self.provider_credentials
            .get(provider_id)
            .is_some_and(ProviderCredential::has_auth_material)
    }

    fn credential_for(&self, provider: &ProviderSpec) -> Option<ProviderCredential> {
        self.provider_credentials
            .get(&provider.id)
            .cloned()
            .or_else(|| {
                (self.use_environment && provider.credential_kind == CredentialKind::ApiKey)
                    .then(|| provider.api_key_from_env().map(ProviderCredential::api_key))
                    .flatten()
            })
    }
}

pub(super) fn resolve_provider_auth(
    provider: &ProviderSpec,
    api_format: ApiFormat,
    auth: &AuthStore,
) -> Result<ResolvedAuth> {
    if provider.auth == AuthRequirement::None {
        return Ok(ResolvedAuth::None);
    }

    if let Some(credential) = auth.credential_for(provider) {
        return resolve_credential(provider, api_format, &credential);
    }

    match provider.auth {
        AuthRequirement::Required => Err(missing_credential_error(provider, api_format)),
        AuthRequirement::Optional | AuthRequirement::None => Ok(ResolvedAuth::None),
    }
}

fn resolve_credential(
    provider: &ProviderSpec,
    api_format: ApiFormat,
    credential: &ProviderCredential,
) -> Result<ResolvedAuth> {
    match credential {
        ProviderCredential::ApiKey(api_key) => resolve_api_key(provider, api_format, api_key.key()),
        ProviderCredential::OAuth(oauth) => resolve_oauth(provider, oauth),
    }
}

fn resolve_oauth(provider: &ProviderSpec, oauth: &OAuthCredential) -> Result<ResolvedAuth> {
    if provider.credential_kind != CredentialKind::OAuth {
        return Err(MimirError::Auth(format!(
            "{} requires an API key, not OAuth credentials.",
            provider.name
        )));
    }

    Ok(ResolvedAuth::OAuth {
        access_token: oauth.access().to_string(),
        account_id: oauth.account_id().map(str::to_string),
    })
}

fn resolve_api_key(
    provider: &ProviderSpec,
    api_format: ApiFormat,
    key: &str,
) -> Result<ResolvedAuth> {
    if provider.credential_kind == CredentialKind::OAuth
        || api_format == ApiFormat::ChatGptResponses
    {
        return Err(MimirError::Auth(format!(
            "{} requires OAuth login, not an API key.",
            provider.name
        )));
    }

    Ok(match api_format {
        ApiFormat::AnthropicMessages | ApiFormat::GoogleGenerativeAi => {
            ResolvedAuth::ApiKey(key.to_string())
        }
        ApiFormat::OpenAiChatCompletions | ApiFormat::OpenAiResponses => {
            ResolvedAuth::Bearer(key.to_string())
        }
        ApiFormat::ChatGptResponses => unreachable!("handled above"),
    })
}

fn missing_credential_error(provider: &ProviderSpec, api_format: ApiFormat) -> MimirError {
    if provider.credential_kind == CredentialKind::OAuth
        || api_format == ApiFormat::ChatGptResponses
    {
        return MimirError::Auth(format!(
            "No OAuth credentials for {}. Connect it from /model.",
            provider.name
        ));
    }

    if provider.env_keys.is_empty() {
        MimirError::Auth(format!("No credentials for {}.", provider.name))
    } else {
        MimirError::Auth(format!(
            "No API key for {}. Set {} in your environment.",
            provider.name,
            provider.env_keys.join(" or ")
        ))
    }
}

fn redacted_credential_names<S: BuildHasher>(
    credentials: &HashMap<String, ProviderCredential, S>,
) -> Vec<String> {
    let mut names = credentials.keys().cloned().collect::<Vec<_>>();
    names.sort();
    names
}
