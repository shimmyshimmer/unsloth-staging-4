// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! WebAssembly test guests from `crates/mimir-plugin/testdata`, built by
//! `cargo guests` into the shared target directory.
use std::path::PathBuf;

/// Path of the built `guest-<name>` component (`-` and `_` are interchangeable).
#[must_use]
pub fn guest_path(name: &str) -> PathBuf {
    let workspace = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(|| workspace.join("target"), |target| workspace.join(target));
    target
        .join("wasm32-wasip2/guest")
        .join(format!("guest_{}.wasm", name.replace('-', "_")))
}

/// Bytes of the built `guest-<name>` component.
///
/// # Panics
///
/// When the guest has not been built; run `cargo guests`.
#[must_use]
pub fn guest(name: &str) -> Vec<u8> {
    let path = guest_path(name);
    std::fs::read(&path).unwrap_or_else(|error| {
        panic!(
            "missing test guest {} ({error}); run `cargo guests`",
            path.display()
        )
    })
}
