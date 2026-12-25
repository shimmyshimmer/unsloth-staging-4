// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Shared provider HTTP error helpers.

use mimir_types::{
    ProviderFailure, StreamEvent, classify_provider_http_failure, classify_provider_stream_failure,
    retry_after_from_headers,
};
use tokio::sync::mpsc;

use crate::STREAM_IDLE_TIMEOUT;

/// Executes a streaming request within the shared provider header deadline.
pub(crate) async fn execute_stream_request(
    client: &reqwest::Client,
    request: reqwest::Request,
    tx: &mpsc::Sender<StreamEvent>,
    provider_name: &str,
) -> Option<reqwest::Response> {
    execute_stream_request_with_timeout(client, request, tx, provider_name, STREAM_IDLE_TIMEOUT)
        .await
}

pub(crate) async fn execute_stream_request_with_timeout(
    client: &reqwest::Client,
    request: reqwest::Request,
    tx: &mpsc::Sender<StreamEvent>,
    provider_name: &str,
    idle_timeout: std::time::Duration,
) -> Option<reqwest::Response> {
    match tokio::time::timeout(idle_timeout, client.execute(request)).await {
        Ok(Ok(response)) => Some(response),
        Ok(Err(error)) => {
            send_network_error(tx, error).await;
            None
        }
        Err(_) => {
            send_stream_error(
                tx,
                stream_failure(
                    format!(
                        "{provider_name} request timed out after {}s waiting for response headers",
                        idle_timeout.as_secs_f64()
                    ),
                    true,
                ),
            )
            .await;
            None
        }
    }
}

/// Sends a classified provider stream error.
pub(crate) async fn send_stream_error(tx: &mpsc::Sender<StreamEvent>, failure: ProviderFailure) {
    let _ = tx.send(StreamEvent::Error { failure }).await;
}

/// Sends a retryable network error.
pub(crate) async fn send_network_error(
    tx: &mpsc::Sender<StreamEvent>,
    error: impl std::fmt::Display,
) {
    send_stream_error(tx, ProviderFailure::retryable(error.to_string(), None)).await;
}

/// Converts a non-success HTTP response into a stream error.
pub(crate) async fn send_http_error(
    tx: &mpsc::Sender<StreamEvent>,
    response: reqwest::Response,
    classify: impl FnOnce(u16, &str, Option<std::time::Duration>) -> ProviderFailure,
) {
    send_http_error_with_timeout(tx, response, classify, STREAM_IDLE_TIMEOUT).await;
}

async fn send_http_error_with_timeout(
    tx: &mpsc::Sender<StreamEvent>,
    response: reqwest::Response,
    classify: impl FnOnce(u16, &str, Option<std::time::Duration>) -> ProviderFailure,
    idle_timeout: std::time::Duration,
) {
    let status = response.status().as_u16();
    let retry_after = retry_after_from_headers(response.headers());
    let body = match tokio::time::timeout(idle_timeout, response.text()).await {
        Ok(body) => body.unwrap_or_default(),
        Err(_) => format!(
            "provider error response body timed out after {}s",
            idle_timeout.as_secs_f64()
        ),
    };
    send_stream_error(tx, classify(status, &body, retry_after)).await;
}

/// Classifies normal provider HTTP errors.
pub(crate) fn provider_response_failure(
    status: u16,
    body: &str,
    retry_after: Option<std::time::Duration>,
) -> ProviderFailure {
    classify_provider_http_failure(status, body, retry_after)
}

/// Classifies provider-supplied stream error events.
pub(crate) fn stream_failure(message: impl Into<String>, retryable_hint: bool) -> ProviderFailure {
    classify_provider_stream_failure(message, retryable_hint, None)
}
