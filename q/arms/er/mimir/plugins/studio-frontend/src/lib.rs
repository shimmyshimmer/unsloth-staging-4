// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Production Mimir process frontend for the private Studio coding bridge.
#[cfg(any(target_os = "wasi", test))]
mod admission;
#[cfg(any(target_os = "wasi", test))]
mod connections;
#[cfg(any(target_os = "wasi", test))]
mod control;
#[cfg(any(target_os = "wasi", test))]
mod inputs;
#[cfg(any(target_os = "wasi", test))]
mod project_files;
#[cfg(any(target_os = "wasi", test))]
mod projection;
#[cfg(any(target_os = "wasi", test))]
mod protocol;
#[cfg(any(target_os = "wasi", test))]
mod public_entry;
#[cfg(any(target_os = "wasi", test))]
mod retention;
#[cfg(target_os = "wasi")]
mod runtime;
#[cfg(any(target_os = "wasi", test))]
mod summary;
#[cfg(any(target_os = "wasi", test))]
mod transfer;
