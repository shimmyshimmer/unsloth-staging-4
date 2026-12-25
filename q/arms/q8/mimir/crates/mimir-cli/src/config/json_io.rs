// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};

use serde::Serialize;
use serde_json::{Map, Value};

/// An object document and its exact on-disk revision, including absence.
///
/// Missing files read as empty objects without creating directories. Paths are
/// made absolute and symlinks followed, so the real file is what gets
/// replaced. Contents are deliberately omitted from Debug (they may be secret).
#[derive(Clone)]
pub(crate) struct DocumentSnapshot {
    path: PathBuf,
    revision: Option<Vec<u8>>,
    value: Value,
}

impl std::fmt::Debug for DocumentSnapshot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DocumentSnapshot")
            .field("path", &self.path)
            .field("exists", &self.revision.is_some())
            .finish_non_exhaustive()
    }
}

impl DocumentSnapshot {
    pub(crate) fn read(path: &Path) -> io::Result<Self> {
        let path = std::path::absolute(path)?;
        if path.file_name().is_none() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "configuration path needs a filename",
            ));
        }
        let path = resolve_document_path(&path)?;
        let revision = match fs::read(&path) {
            Ok(bytes) => Some(bytes),
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => return Err(error),
        };
        let value = match &revision {
            Some(bytes) => serde_json::from_slice(bytes).map_err(|error| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("failed to parse {}: {error}", path.display()),
                )
            })?,
            None => Value::Object(Map::new()),
        };
        if !value.is_object() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{} is not a JSON object", path.display()),
            ));
        }
        #[cfg(test)]
        AFTER_READ.with(|slot| {
            let observer = if slot
                .borrow()
                .as_ref()
                .is_some_and(|(target, _)| target == &path)
            {
                slot.borrow_mut().take()
            } else {
                None
            };
            if let Some((_, observer)) = observer {
                observer();
            }
        });
        Ok(Self {
            path,
            revision,
            value,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn value(&self) -> &Value {
        &self.value
    }

    /// Commit an edit of the current object if the document still has this
    /// snapshot's revision; a stale revision returns `WouldBlock`, and callers
    /// must refresh rather than silently retry a user edit (see [`Self::modify`]).
    ///
    /// Unknown fields survive because the closure edits the current object. The
    /// returned snapshot is the committed revision.
    pub(crate) fn update(
        &self,
        edit: impl FnOnce(&mut Map<String, Value>) -> io::Result<()>,
    ) -> io::Result<Self> {
        self.update_with_inputs(&[], edit)
    }

    /// Protect retained semantic validation inputs and the exact target revision
    /// together. All native writers use these same stable OS lock identities;
    /// sorted, deduplicated paths prevent alias/reentrant locks and lock inversion.
    /// Input formatting changes alone do not invalidate semantic validation.
    pub(crate) fn update_with_inputs(
        &self,
        inputs: &[Self],
        edit: impl FnOnce(&mut Map<String, Value>) -> io::Result<()>,
    ) -> io::Result<Self> {
        let _writer = WRITERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let _documents = document_writers(
            std::iter::once(self.path.as_path()).chain(inputs.iter().map(Self::path)),
        )?;
        for input in inputs {
            let current = Self::read(input.path())?;
            if current.path != input.path || current.value != input.value {
                return Err(stale(input.path()));
            }
        }
        let mut current = Self::read(&self.path)?;
        self.check_revision(&current)?;
        edit(
            current
                .value
                .as_object_mut()
                .expect("validated object document"),
        )?;
        let bytes = json_bytes(&current.value)?;
        commit_locked(&self.path, self.revision.as_deref(), &bytes)?;
        current.revision = Some(bytes);
        Ok(current)
    }

    /// Read-edit-commit for machine writers: a concurrent change is re-read and
    /// the edit re-applied, up to three attempts.
    pub(crate) fn modify(
        path: &Path,
        mut edit: impl FnMut(&mut Map<String, Value>) -> io::Result<()>,
    ) -> io::Result<Self> {
        let mut attempts = 0;
        loop {
            match Self::read(path)?.update(&mut edit) {
                Err(error) if error.kind() == io::ErrorKind::WouldBlock && attempts < 2 => {
                    attempts += 1;
                }
                result => return result,
            }
        }
    }

    fn check_revision(&self, current: &Self) -> io::Result<()> {
        if self.path != current.path || self.revision != current.revision {
            return Err(stale(&self.path));
        }
        Ok(())
    }
}

#[cfg(test)]
type ReadObserver = (PathBuf, Box<dyn FnOnce()>);

#[cfg(test)]
thread_local! {
    static AFTER_READ: std::cell::RefCell<Option<ReadObserver>> = const { std::cell::RefCell::new(None) };
}

/// In-process writers serialize before validation. A per-document OS writer
/// lock also orders native writers in other processes through the final revision
/// check and replacement; noncooperating external editors are revision-rechecked.
static WRITERS: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Atomically replace `path` with `bytes` if it still holds exactly `expected`
/// (`None`: absent), else `WouldBlock`. New files are private (0600 on Unix);
/// replacements keep the existing permissions. A directory-sync failure after
/// the commit is only logged, so it cannot invite a duplicate edit.
pub(crate) fn replace_if_unchanged(
    path: &Path,
    expected: Option<&[u8]>,
    bytes: &[u8],
) -> io::Result<()> {
    let _writer = WRITERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = resolve_document_path(&std::path::absolute(path)?)?;
    let _documents = document_writers(std::iter::once(path.as_path()))?;
    commit_locked(&path, expected, bytes)
}

fn stale(path: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::WouldBlock,
        format!(
            "{} changed since it was read; refresh before saving",
            path.display()
        ),
    )
}

fn document_writers<'a>(paths: impl Iterator<Item = &'a Path>) -> io::Result<Vec<fs::File>> {
    paths
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        // Absent/read-only inputs also participate, without creating anything
        // in their directories. Only the actual commit target needs write access.
        .map(document_writer)
        .collect()
}

/// Caller holds WRITERS and every participating document's OS writer lock.
/// Never reacquire a lock here: `update_with_inputs` may include the target itself.
fn commit_locked(path: &Path, expected: Option<&[u8]>, bytes: &[u8]) -> io::Result<()> {
    let parent = path.parent().expect("absolute document path has parent");
    let current = || match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error),
    };
    // Another native writer may have committed before acquisition of all locks.
    if current()?.as_deref() != expected {
        return Err(stale(path));
    }
    fs::create_dir_all(parent)?;
    let mut temporary = tempfile::NamedTempFile::new_in(parent)?;
    temporary.write_all(bytes)?;
    if let Ok(metadata) = fs::metadata(path) {
        temporary
            .as_file()
            .set_permissions(metadata.permissions())?;
    }
    temporary.as_file().sync_all()?;
    // Recheck immediately before committing to catch noncooperating edits.
    if current()?.as_deref() != expected {
        return Err(stale(path));
    }
    mimir_memory::atomic_file::replace(temporary.path(), path)?;
    if let Err(error) = mimir_memory::atomic_file::sync_parent(parent) {
        tracing::warn!(path = %path.display(), %error, "file committed but directory sync failed");
    }
    Ok(())
}

/// One private registry per OS user, independent of configurable HOME/TMPDIR/
/// XDG/agent profiles. Input directories may be read-only or absent. Lock files
/// must never be unlinked on release: another process can already hold that inode.
fn writer_registry() -> io::Result<PathBuf> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::{DirBuilderExt as _, MetadataExt as _};
        // SAFETY: geteuid has no arguments or memory preconditions.
        let uid = unsafe { nix::libc::geteuid() };
        let root = PathBuf::from(format!("/tmp/mimir-config-write-locks-{uid}"));
        match fs::DirBuilder::new().mode(0o700).create(&root) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
        let metadata = fs::symlink_metadata(&root)?;
        if !metadata.is_dir() || metadata.uid() != uid || metadata.mode() & 0o077 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "configuration writer registry is not a private user-owned directory",
            ));
        }
        Ok(root)
    }
    #[cfg(not(unix))]
    {
        // On Windows dirs uses the OS LocalAppData known folder, not HOME/TMPDIR.
        let root = dirs::cache_dir()
            .ok_or_else(|| io::Error::other("OS user cache directory is unavailable"))?
            .join("mimir/config-write-locks");
        fs::create_dir_all(&root)?;
        if !fs::symlink_metadata(&root)?.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "configuration writer registry is not a user directory",
            ));
        }
        Ok(root)
    }
}

/// All callers supply the canonical absolute snapshot path (including retained
/// missing tails). SHA-256 is stable across native processes/toolchain versions;
/// aliases resolve to the same identity, even when another profile uses them.
fn document_writer_path(path: &Path) -> io::Result<PathBuf> {
    use sha2::Digest as _;
    use std::fmt::Write as _;
    let mut hash = sha2::Sha256::new();
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt as _;
        for unit in path.as_os_str().encode_wide() {
            hash.update(unit.to_le_bytes());
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        hash.update(path.as_os_str().as_bytes());
    }
    let mut name = String::with_capacity(69);
    for byte in &hash.finalize() {
        write!(name, "{byte:02x}").expect("formatting into a String cannot fail");
    }
    name.push_str(".lock");
    Ok(writer_registry()?.join(name))
}

fn document_writer(path: &Path) -> io::Result<fs::File> {
    let mut options = OpenOptions::new();
    options.create(true).truncate(false).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.mode(0o600).custom_flags(nix::libc::O_NOFOLLOW);
    }
    let lock = options.open(document_writer_path(path)?)?;
    match lock.try_lock() {
        Ok(()) => Ok(lock),
        Err(fs::TryLockError::WouldBlock) => Err(io::Error::new(
            io::ErrorKind::ResourceBusy,
            "configuration document is being saved; retry after the other writer finishes",
        )),
        Err(fs::TryLockError::Error(error)) => Err(error),
    }
}

/// Reject links (including dangling links) and non-file destinations before any
/// read/open. Checking ancestors also prevents a missing file under a linked
/// directory from escaping the selected configuration location.
/// The real file behind `path`: symlinks (a dotfiles-managed agent directory,
/// a linked settings file) are followed, so writes replace the target and
/// leave the link in place. Missing trailing components are kept as given.
fn resolve_document_path(path: &Path) -> io::Result<PathBuf> {
    let mut missing = Vec::new();
    let mut existing = path;
    let resolved = loop {
        match fs::canonicalize(existing) {
            Ok(real) => break real,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                let (Some(name), Some(parent)) = (existing.file_name(), existing.parent()) else {
                    return Err(error);
                };
                missing.push(name.to_owned());
                existing = parent;
            }
            Err(error) => return Err(error),
        }
    };
    let resolved = missing
        .into_iter()
        .rev()
        .fold(resolved, |path, name| path.join(name));
    if resolved.exists() && !resolved.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{} is not a regular file", resolved.display()),
        ));
    }
    Ok(resolved)
}

pub(super) fn read_optional_json(path: &Path, warnings: &mut Vec<String>) -> Option<Value> {
    match read_optional_json_for_update(path) {
        Ok(value) => value,
        Err(error) => {
            warnings.push(error.to_string());
            None
        }
    }
}

fn read_optional_json_for_update(path: &Path) -> io::Result<Option<Value>> {
    match fs::read_to_string(path) {
        Ok(contents) => serde_json::from_str(&contents).map(Some).map_err(|error| {
            io::Error::other(format!("failed to parse {}: {error}", path.display()))
        }),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(io::Error::new(
            error.kind(),
            format!("failed to read {}: {error}", path.display()),
        )),
    }
}

pub(super) fn object_field<'a>(
    root: &'a mut Map<String, Value>,
    key: &str,
) -> &'a mut Map<String, Value> {
    if !root.get(key).is_some_and(Value::is_object) {
        root.insert(key.to_string(), Value::Object(Map::new()));
    }
    root.get_mut(key)
        .and_then(Value::as_object_mut)
        .expect("object field was inserted")
}

/// Atomically replace a machine-owned file (caches) with no revision check.
pub(super) fn write_atomic<T: Serialize>(path: &Path, value: &T) -> io::Result<Option<String>> {
    write_atomic_with_parent_sync(path, value, mimir_memory::atomic_file::sync_parent)
}

pub(super) fn write_atomic_with_parent_sync<T: Serialize>(
    path: &Path,
    value: &T,
    sync_parent: impl FnOnce(&Path) -> io::Result<()>,
) -> io::Result<Option<String>> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("cache.json");
    let temp_path = parent.join(format!(".{file_name}.{}.tmp", std::process::id()));
    let commit_result = (|| {
        let mut temp = io::BufWriter::new(
            OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&temp_path)?,
        );
        serde_json::to_writer_pretty(&mut temp, value)?;
        temp.write_all(b"\n")?;
        temp.into_inner()
            .map_err(io::IntoInnerError::into_error)?
            .sync_all()?;
        mimir_memory::atomic_file::replace(&temp_path, path)
    })();
    if let Err(error) = commit_result {
        let _ = fs::remove_file(&temp_path);
        return Err(error);
    }

    // The replacement is committed; directory sync only strengthens crash durability.
    Ok(sync_parent(parent).err().map(|error| {
        format!(
            "cache {} was updated, but failed to sync directory {}: {error}",
            path.display(),
            parent.display()
        )
    }))
}

fn json_bytes(value: &impl Serialize) -> io::Result<Vec<u8>> {
    let mut json = serde_json::to_vec_pretty(value).map_err(io::Error::other)?;
    json.push(b'\n');
    Ok(json)
}
