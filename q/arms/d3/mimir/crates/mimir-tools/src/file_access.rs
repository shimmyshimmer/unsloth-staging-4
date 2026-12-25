// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! File access shared by an agent tree.
//!
//! Every agent of a tree reads and writes files through one [`FileAccess`], so
//! a read never sees another agent's write half done. Within one parallel tool
//! batch, file tools also take their access in call order (see [`CallOrder`]),
//! so what a batch reads and writes does not depend on which call finishes
//! first.

use parking_lot::Mutex;
use std::sync::Arc;

/// Read/write exclusion over the files of an agent tree. Clones share it.
#[derive(Clone, Default)]
pub struct FileAccess(Arc<tokio::sync::RwLock<()>>);

impl FileAccess {
    /// Shared access, held while files are read and their results rendered.
    pub async fn read(&self) -> tokio::sync::RwLockReadGuard<'_, ()> {
        self.0.read().await
    }

    /// Exclusive access, held from a call's first read through its last write.
    pub async fn write(&self) -> FileWrites {
        FileWrites(Arc::new(Arc::clone(&self.0).write_owned().await))
    }
}

/// Orders file access within one parallel tool batch by call position.
#[derive(Clone)]
pub struct CallOrder {
    state: Arc<OrderState>,
}

struct OrderState {
    finished: Mutex<Vec<bool>>,
    changed: tokio::sync::Notify,
}

impl CallOrder {
    #[must_use]
    pub fn new(calls: usize) -> Self {
        Self {
            state: Arc::new(OrderState {
                finished: Mutex::new(vec![false; calls]),
                changed: tokio::sync::Notify::new(),
            }),
        }
    }

    /// The turn of the call at `position`. The caller holds it until the call
    /// finishes; a call that touches no files drops it at once.
    #[must_use]
    pub fn turn(&self, position: usize) -> CallTurn {
        CallTurn {
            order: self.clone(),
            position,
        }
    }
}

/// One call's place in its batch's file access order. Dropping it lets later
/// calls take file access.
pub struct CallTurn {
    order: CallOrder,
    position: usize,
}

impl CallTurn {
    /// The handle the call's tool waits on; see [`read_files`] and [`write_files`].
    #[must_use]
    pub fn waiter(&self) -> CallOrderWait {
        CallOrderWait {
            order: self.order.clone(),
            position: self.position,
        }
    }
}

impl Drop for CallTurn {
    fn drop(&mut self) {
        let state = &self.order.state;
        if let Some(finished) = state.finished.lock().get_mut(self.position) {
            *finished = true;
        }
        state.changed.notify_waiters();
    }
}

/// Tool-context extension that lets a call wait for its turn.
#[derive(Clone)]
pub struct CallOrderWait {
    order: CallOrder,
    position: usize,
}

impl CallOrderWait {
    async fn wait(&self) {
        let state = &self.order.state;
        loop {
            // Registered before the check, so a release in between still wakes it.
            let changed = state.changed.notified();
            if state.finished.lock()[..self.position]
                .iter()
                .all(|finished| *finished)
            {
                return;
            }
            changed.await;
        }
    }
}

/// Shared file access for a call that reads files and renders their rows.
/// No write in the agent tree lands between its read and its render, so it
/// never reconciles text older than a write it raced with.
pub(crate) async fn read_files(ctx: &crate::ToolContext) -> tokio::sync::RwLockReadGuard<'_, ()> {
    wait_for_call_turn(ctx).await;
    ctx.tool_runtime.file_access().read().await
}

/// Exclusive file access for a call that writes files, so an edit is written
/// against the same text it was resolved in.
pub(crate) async fn write_files(ctx: &crate::ToolContext) -> FileWrites {
    wait_for_call_turn(ctx).await;
    ctx.tool_runtime.file_access().write().await
}

/// A call's exclusive file access, held from its first read through its last
/// write.
pub struct FileWrites(Arc<tokio::sync::OwnedRwLockWriteGuard<()>>);

impl FileWrites {
    /// Writes `text` to `path`, creating missing parent directories. The write
    /// keeps this access and `mimir_write` until it finishes, even if the
    /// calling future is dropped, so no reader of the tree sees it half done.
    pub(crate) async fn write(
        &self,
        path: std::path::PathBuf,
        text: String,
        mimir_write: crate::file_context::MimirFileWriteGuard,
    ) -> std::io::Result<()> {
        let access = Arc::clone(&self.0);
        tokio::task::spawn_blocking(move || {
            let _held = (access, mimir_write);
            if let Some(parent) = path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
            {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&path, text)
        })
        .await
        .map_err(std::io::Error::other)?
    }
}

/// Waits until every earlier call of this call's batch has finished, so file
/// tools touch files in call order. Calls outside a batch proceed at once.
pub(crate) async fn wait_for_call_turn(ctx: &crate::ToolContext) {
    if let Some(wait) = ctx.extensions.get::<CallOrderWait>() {
        wait.wait().await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn file_access_follows_call_order() {
        let order = CallOrder::new(3);
        let (first, second, third) = (order.turn(0), order.turn(1), order.turn(2));
        first.waiter().wait().await;
        let third_wait = third.waiter();
        // A call that touches no files releases its turn at once.
        drop(second);
        let finished = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let later = tokio::spawn({
            let finished = finished.clone();
            async move {
                third_wait.wait().await;
                finished.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        });
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(
            !finished.load(std::sync::atomic::Ordering::SeqCst),
            "the first call still holds its turn"
        );
        drop(first);
        later.await.unwrap();
        assert!(finished.load(std::sync::atomic::Ordering::SeqCst));
        drop(third);
    }

    #[tokio::test]
    async fn a_read_waits_for_a_write_of_another_agent_in_the_tree() {
        use crate::Tool as _;

        let temp = tempfile::tempdir().unwrap();
        std::fs::write(temp.path().join("sample.txt"), "text\n").unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let mut child = ctx.clone();
        child.tool_runtime =
            crate::ToolRuntimeState::new().with_file_access(ctx.tool_runtime.file_access().clone());
        let held = write_files(&child).await;
        let read = crate::file_read::ReadFileTool
            .execute(serde_json::json!({"paths": ["sample.txt"]}), &ctx);
        tokio::pin!(read);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(50), &mut read)
                .await
                .is_err(),
            "the read waits for the child's write"
        );
        drop(held);
        let result = tokio::time::timeout(std::time::Duration::from_secs(5), read)
            .await
            .expect("the read proceeds once the write ends");
        assert!(!result.is_error, "{}", result.content);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_dropped_write_keeps_file_access_until_it_finishes() {
        let temp = tempfile::tempdir().unwrap();
        let ctx = crate::test_support::tool_context(temp.path().to_path_buf());
        let pipe = temp.path().join("pipe");
        let made = std::process::Command::new("mkfifo").arg(&pipe).status();
        assert!(made.unwrap().success());
        let access = write_files(&ctx).await;
        let guard = ctx.tool_runtime.begin_mimir_file_write(&pipe);
        // Writing to the pipe blocks until it has a reader; the caller gives up first.
        let write = access.write(pipe.clone(), "text".into(), guard);
        let gave_up = tokio::time::timeout(std::time::Duration::from_millis(50), write)
            .await
            .is_err();
        drop(access);
        let held = ctx.tool_runtime.file_access().0.try_read().is_err();
        // Unblock the write before asserting, so a failure cannot hang shutdown.
        let reader = std::thread::spawn(move || std::fs::read_to_string(pipe).unwrap());
        let reopened = tokio::time::timeout(std::time::Duration::from_secs(5), read_files(&ctx))
            .await
            .is_ok();
        assert_eq!(reader.join().unwrap(), "text");
        assert!(gave_up);
        assert!(held, "the unfinished write holds file access");
        assert!(reopened, "access returns once the write finishes");
    }
}
