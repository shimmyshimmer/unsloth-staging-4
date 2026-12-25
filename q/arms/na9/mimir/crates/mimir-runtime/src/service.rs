// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::any::{Any, TypeId};
use std::collections::HashSet;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

/// Typed semantic identity for a service.
///
/// The name participates in identity, so multiple keys may intentionally carry
/// the same Rust value type.
pub struct ServiceKey<T> {
    name: &'static str,
    marker: PhantomData<fn() -> T>,
}

impl<T> ServiceKey<T> {
    #[must_use]
    pub const fn new(name: &'static str) -> Self {
        Self {
            name,
            marker: PhantomData,
        }
    }

    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.name
    }
}

impl<T> Clone for ServiceKey<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for ServiceKey<T> {}

impl<T> fmt::Debug for ServiceKey<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("ServiceKey")
            .field(&self.name)
            .finish()
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct ServiceId {
    name: &'static str,
    value_type: TypeId,
}

impl ServiceId {
    pub(crate) fn of<T: 'static>(key: ServiceKey<T>) -> Self {
        Self {
            name: key.name,
            value_type: TypeId::of::<T>(),
        }
    }

    pub(crate) const fn name(self) -> &'static str {
        self.name
    }
}

pub(crate) type ServiceValue = Arc<dyn Any + Send + Sync>;

/// Immutable service requirements and provisions declared by a component.
#[derive(Clone, Debug, Default)]
pub struct ComponentSpec {
    requirements: Vec<ServiceId>,
    optional: Vec<ServiceId>,
    provisions: Vec<ServiceId>,
}

impl ComponentSpec {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn require<T>(mut self, key: ServiceKey<T>) -> Self
    where
        T: Clone + Send + Sync + 'static,
    {
        let id = ServiceId::of(key);
        self.optional.retain(|optional| *optional != id);
        if !self.requirements.contains(&id) {
            self.requirements.push(id);
        }
        self
    }

    /// Use the service when it is published, without waiting for it. The
    /// component reactivates when the provider appears, is replaced, or leaves;
    /// that happens after the provider's `mount` returns, not before.
    /// [`ActivationScope::try_require`](crate::ActivationScope::try_require)
    /// reports whether it is present.
    #[must_use]
    pub fn optional<T>(mut self, key: ServiceKey<T>) -> Self
    where
        T: Clone + Send + Sync + 'static,
    {
        let id = ServiceId::of(key);
        if !self.requirements.contains(&id) && !self.optional.contains(&id) {
            self.optional.push(id);
        }
        self
    }

    #[must_use]
    pub fn provide<T>(mut self, key: ServiceKey<T>) -> Self
    where
        T: Clone + Send + Sync + 'static,
    {
        let id = ServiceId::of(key);
        if !self.provisions.contains(&id) {
            self.provisions.push(id);
        }
        self
    }

    pub(crate) fn requirements(&self) -> &[ServiceId] {
        &self.requirements
    }

    pub(crate) fn provisions(&self) -> &[ServiceId] {
        &self.provisions
    }

    pub(crate) fn optional_requirements(&self) -> &[ServiceId] {
        &self.optional
    }

    /// Every service the component may borrow, required or optional.
    pub(crate) fn requirement_set(&self) -> HashSet<ServiceId> {
        self.requirements
            .iter()
            .chain(&self.optional)
            .copied()
            .collect()
    }

    pub(crate) fn provision_set(&self) -> HashSet<ServiceId> {
        self.provisions.iter().copied().collect()
    }
}
