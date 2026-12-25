// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Build Mimir plugins as WebAssembly components with ordinary Cargo projects.

#[allow(
    clippy::all,
    clippy::pedantic,
    reason = "wit-bindgen owns generated ABI code"
)]
pub mod bindings {
    include!(concat!(env!("OUT_DIR"), "/sdk_bindings.rs"));
}

#[doc(hidden)]
#[allow(
    clippy::all,
    clippy::pedantic,
    reason = "wit-bindgen owns generated ABI code"
)]
pub mod __exports {
    include!(concat!(env!("OUT_DIR"), "/exports.rs"));
}

include!(concat!(env!("OUT_DIR"), "/export-macro.rs"));

/// Capability interface aliases, independent of their generated package paths.
pub mod raw {
    include!(concat!(env!("OUT_DIR"), "/import-aliases.rs"));
}
pub use schemars;
pub use serde;
pub use serde_json;
pub use wit_bindgen;

/// Generated callback traits for authors using the raw contract directly.
pub mod exports {
    include!(concat!(env!("OUT_DIR"), "/export-aliases.rs"));
}

pub use bindings::{wit_future, wit_stream};
pub use raw::plugin_runtime::{CallContext, Capability};

/// Whether this activation has an optional host service. Without it, calls to
/// that interface fail as unavailable; the plugin reactivates when it appears.
#[must_use]
pub fn has(capability: Capability) -> bool {
    raw::plugin_runtime::capabilities().contains(&capability)
}
mod plugin;
pub use plugin::*;
pub mod bus;
pub mod json;
mod macros;
pub mod model;
mod session;
pub use session::notify_current;
pub mod tool;
pub use tool::Tool;

pub mod tool_updates;
pub mod ui;

/// Initialize Rust's per-instance working directory before plugin activation.
/// wasi-libc defaults to `/` instead of reading the WASI initial directory.
#[cfg(target_os = "wasi")]
#[doc(hidden)]
pub fn __initialize_wasi() {
    if let Some(directory) = wasip3::cli::environment::get_initial_cwd() {
        std::env::set_current_dir(&directory).unwrap_or_else(|error| {
            panic!("cannot initialize plugin working directory {directory}: {error}")
        });
    }
}

/// Drives a callback until it completes or its invocation is cancelled.
#[doc(hidden)]
pub async fn __cancellable<T>(
    context: &CallContext,
    future: impl std::future::Future<Output = T>,
) -> Option<T> {
    use std::{
        future::{Future, poll_fn},
        pin::pin,
        task::Poll,
    };
    let mut cancelled = pin!(context.cancelled());
    let mut future = pin!(future);
    poll_fn(|cx| {
        if cancelled.as_mut().poll(cx).is_ready() {
            Poll::Ready(None)
        } else {
            future.as_mut().poll(cx).map(Some)
        }
    })
    .await
}

/// The shared public transcript allowlist, compiled against each carrier's WIT types.
pub mod public_rows {
    use crate::raw::{agent_types as agent, json, presentation, session_control as api};
    include!("public_rows.rs");
}
