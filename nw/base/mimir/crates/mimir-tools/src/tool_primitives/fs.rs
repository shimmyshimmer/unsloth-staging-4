// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! File path primitives.

use std::path::{Component, Path, PathBuf};

/// Resolves a path against a working directory without filesystem I/O.
#[must_use]
pub fn resolve_path(path: impl AsRef<Path>, working_dir: impl AsRef<Path>) -> PathBuf {
    let path = path.as_ref();
    let mut resolved = if path.is_absolute() {
        PathBuf::new()
    } else {
        working_dir.as_ref().to_path_buf()
    };

    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            Component::RootDir | Component::Prefix(_) => resolved.push(component.as_os_str()),
            Component::Normal(part) => resolved.push(part),
        }
    }
    resolved
}
