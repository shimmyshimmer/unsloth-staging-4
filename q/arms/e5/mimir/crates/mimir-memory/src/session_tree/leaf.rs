// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Active branch leaf targets.

use super::transcript::SessionTranscript;

use serde::{Deserialize, Serialize};

/// Target used when resolving a session branch.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize)]
pub enum SessionLeafTarget {
    /// Use the transcript's latest branch entry.
    #[default]
    Default,
    /// Use the root before any branch entry.
    Root,
    /// Use a specific branch entry.
    Entry(String),
}

impl SessionLeafTarget {
    /// Creates a target for one branch entry.
    #[must_use]
    pub fn entry(id: impl Into<String>) -> Self {
        Self::Entry(id.into())
    }

    /// Creates a root or entry target from an optional entry id.
    #[must_use]
    pub fn from_entry_id(id: Option<String>) -> Self {
        id.map_or(Self::Root, Self::Entry)
    }

    /// Resolves this target to a concrete entry id for a transcript.
    #[must_use]
    pub fn resolved_entry_id(&self, transcript: &SessionTranscript) -> Option<String> {
        match self {
            Self::Default => transcript.default_leaf_id(),
            Self::Root => None,
            Self::Entry(id) => {
                let id = id.trim();
                (!id.is_empty()).then(|| id.to_string())
            }
        }
    }

    pub(crate) fn entry_id_or_else(
        self,
        default: impl FnOnce() -> Option<String>,
    ) -> Option<String> {
        match self {
            Self::Default => default(),
            Self::Root => None,
            Self::Entry(id) => {
                let id = id.trim();
                (!id.is_empty()).then(|| id.to_string())
            }
        }
    }

    pub(crate) fn from_path(id: Option<&str>) -> Self {
        id.map_or(Self::Root, |id| Self::Entry(id.to_string()))
    }

    pub(crate) fn from_owned(id: Option<String>) -> Self {
        id.map_or(Self::Root, Self::Entry)
    }
}

/// Concrete root-or-entry leaf captured by a session revision.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum SessionRevisionLeaf {
    /// The session root before any branch entry.
    Root,
    /// One concrete branch entry.
    Entry {
        /// Stable session entry identifier.
        #[serde(rename = "entryId")]
        entry_id: String,
    },
}

impl SessionRevisionLeaf {
    /// Creates a concrete entry leaf.
    #[must_use]
    pub fn entry(entry_id: impl Into<String>) -> Self {
        Self::Entry {
            entry_id: entry_id.into(),
        }
    }

    /// Returns the concrete entry identifier, if present.
    #[must_use]
    pub fn entry_id(&self) -> Option<&str> {
        match self {
            Self::Root => None,
            Self::Entry { entry_id } => Some(entry_id),
        }
    }

    /// Converts this concrete leaf into a session target.
    #[must_use]
    pub fn to_target(&self) -> SessionLeafTarget {
        match self {
            Self::Root => SessionLeafTarget::Root,
            Self::Entry { entry_id } => SessionLeafTarget::Entry(entry_id.clone()),
        }
    }
}

impl SessionRevisionLeaf {
    pub(crate) fn from_normalized_target(target: SessionLeafTarget) -> Self {
        match target {
            SessionLeafTarget::Root => Self::Root,
            SessionLeafTarget::Entry(entry_id) => Self::entry(entry_id),
            SessionLeafTarget::Default => {
                unreachable!("session revision leaves must be normalized before conversion")
            }
        }
    }
}

/// Optimistic-concurrency revision for one concrete session leaf.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[serde(rename_all = "camelCase")]
pub struct SessionRevision {
    /// Number of durable session entries observed by the caller.
    ///
    /// Headers and blank lines do not count. Every persisted [`SessionEntry`](super::SessionEntry)
    /// counts once, including active-leaf navigation and branch-summary records.
    pub generation: u64,
    /// Concrete root or entry leaf observed at that generation.
    pub active_leaf: SessionRevisionLeaf,
}

impl SessionRevision {
    /// Creates a revision from a generation and concrete leaf.
    #[must_use]
    pub const fn new(generation: u64, active_leaf: SessionRevisionLeaf) -> Self {
        Self {
            generation,
            active_leaf,
        }
    }
}
