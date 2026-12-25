// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Cross-platform process tree control for shell commands.

use std::time::Duration;

const TERMINATION_GRACE: Duration = Duration::from_millis(100);

#[cfg(target_os = "linux")]
mod owner_loss;

/// Keeps Linux owner-loss protection active until the shell supervisor settles.
#[must_use = "keep shell ownership alive through process and output settlement"]
pub struct ShellOwnership {
    #[cfg(target_os = "linux")]
    protection: owner_loss::Ownership,
}

/// Exact guardian retirement signal shared with retained terminal cancellation.
#[derive(Clone)]
pub struct ShellRetirement {
    #[cfg(target_os = "linux")]
    protection: owner_loss::Retirement,
}

impl ShellRetirement {
    /// Terminates only the owned group, retaining its anchor through the grace period.
    pub async fn terminate(&self) -> std::io::Result<()> {
        #[cfg(target_os = "linux")]
        self.protection.terminate().await?;
        Ok(())
    }

    /// Coordinates synchronous teardown with every pending async force step.
    pub fn force(&self) -> std::io::Result<()> {
        #[cfg(target_os = "linux")]
        self.protection.force()?;
        Ok(())
    }
}

impl ShellOwnership {
    /// The launch's exact guardian, without retaining the supervisor lifetime pipe.
    pub fn retirement(&self) -> Option<ShellRetirement> {
        #[cfg(target_os = "linux")]
        {
            self.protection
                .retirement()
                .map(|protection| ShellRetirement { protection })
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    /// Attaches the exact guardian identity after successful shell spawn.
    pub fn watch(&mut self, pid: u32) -> std::io::Result<()> {
        #[cfg(target_os = "linux")]
        self.protection.watch(pid)?;
        #[cfg(not(target_os = "linux"))]
        let _ = pid;
        Ok(())
    }

    /// Whether the group still holds processes beside the guardian.
    pub fn has_other_processes(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.protection.has_other_processes()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    /// Retires the private group and awaits its exact guardian before settlement.
    /// Returns whether the command lifetime `deadline` expired before the group
    /// retired; a bounded forced cleanup within that lifetime returns `false`.
    pub async fn retire(self, deadline: tokio::time::Instant) -> std::io::Result<bool> {
        #[cfg(target_os = "linux")]
        {
            self.protection.retire(deadline).await
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = deadline;
            Ok(false)
        }
    }
}

/// Gives a spawned shell a tree boundary when the platform supports it.
/// Linux also requires kernel pidfds so abrupt native-owner loss retires the group.
pub fn configure_shell_command(
    command: &mut tokio::process::Command,
) -> std::io::Result<ShellOwnership> {
    configure_platform_command(command);
    #[cfg(target_os = "linux")]
    let ownership = ShellOwnership {
        protection: owner_loss::configure(command)?,
    };
    #[cfg(not(target_os = "linux"))]
    let ownership = ShellOwnership {};
    Ok(ownership)
}

/// Gives a process its own group.
#[cfg(unix)]
pub fn configure_platform_command(command: &mut tokio::process::Command) {
    command.process_group(0);
}

#[cfg(windows)]
pub fn configure_platform_command(command: &mut tokio::process::Command) {
    // Isolate each shell in its own Windows process group. `taskkill /T` then owns a stable
    // descendant root even when the host itself is already running inside a job object.
    const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
    command.creation_flags(CREATE_NEW_PROCESS_GROUP);
}

#[cfg(not(any(unix, windows)))]
pub fn configure_platform_command(_command: &mut tokio::process::Command) {}

/// Terminates a shell process tree and waits briefly for shutdown.
#[cfg(not(target_os = "linux"))]
pub async fn terminate_process_tree(pid: u32) {
    soft_terminate_process_tree_blocking(pid);
    // Keep the delay short: this is used in cancellation paths where returning promptly matters,
    // but a small grace period lets SIGTERM/taskkill reap cooperative children before fallback.
    tokio::time::sleep(TERMINATION_GRACE).await;
    #[cfg(test)]
    crate::test_support::before_shell_force().await;
    force_terminate_process_tree_blocking(pid);
}

/// Terminates what is left of a shell's process group after the shell itself
/// was reaped. Only the group is signalled: the reaped PID may already name an
/// unrelated process, but the group ID stays reserved while any member lives.
#[cfg(not(target_os = "linux"))]
pub async fn terminate_process_group(pid: u32) {
    signal_process_group(pid, false);
    tokio::time::sleep(TERMINATION_GRACE).await;
    signal_process_group(pid, true);
}

#[cfg(all(unix, not(target_os = "linux")))]
fn signal_process_group(pid: u32, force: bool) {
    let Ok(pid) = i32::try_from(pid) else {
        return;
    };
    let signal = if force {
        nix::sys::signal::Signal::SIGKILL
    } else {
        nix::sys::signal::Signal::SIGTERM
    };
    let _ = nix::sys::signal::kill(nix::unistd::Pid::from_raw(-pid), signal);
}

// Windows trees are addressed through the root PID, which is gone once reaped.
#[cfg(not(unix))]
fn signal_process_group(_pid: u32, _force: bool) {}

/// Terminates a shell process tree from synchronous teardown paths.
#[cfg(not(target_os = "linux"))]
pub fn terminate_process_tree_blocking(pid: u32) {
    soft_terminate_process_tree_blocking(pid);
    std::thread::sleep(TERMINATION_GRACE);
    force_terminate_process_tree_blocking(pid);
}

#[cfg(all(unix, not(target_os = "linux")))]
fn soft_terminate_process_tree_blocking(pid: u32) {
    let Ok(pid) = i32::try_from(pid) else {
        return;
    };
    let group = nix::unistd::Pid::from_raw(-pid);
    let child = nix::unistd::Pid::from_raw(pid);
    let _ = nix::sys::signal::kill(group, nix::sys::signal::Signal::SIGTERM);
    let _ = nix::sys::signal::kill(child, nix::sys::signal::Signal::SIGTERM);
}

#[cfg(all(unix, not(target_os = "linux")))]
fn force_terminate_process_tree_blocking(pid: u32) {
    let Ok(pid) = i32::try_from(pid) else {
        return;
    };
    let group = nix::unistd::Pid::from_raw(-pid);
    let child = nix::unistd::Pid::from_raw(pid);
    let _ = nix::sys::signal::kill(group, nix::sys::signal::Signal::SIGKILL);
    let _ = nix::sys::signal::kill(child, nix::sys::signal::Signal::SIGKILL);
}

#[cfg(windows)]
fn soft_terminate_process_tree_blocking(pid: u32) {
    let _ = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
}

#[cfg(windows)]
fn force_terminate_process_tree_blocking(pid: u32) {
    let _ = std::process::Command::new("taskkill")
        .args(["/PID", &pid.to_string(), "/T", "/F"])
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status();
}

#[cfg(not(any(unix, windows)))]
fn soft_terminate_process_tree_blocking(_pid: u32) {}

#[cfg(not(any(unix, windows)))]
fn force_terminate_process_tree_blocking(_pid: u32) {}
