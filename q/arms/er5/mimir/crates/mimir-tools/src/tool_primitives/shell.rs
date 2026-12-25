// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Platform shell detection and state-wrapper helpers.

use base64::Engine as _;
use base64::engine::general_purpose::URL_SAFE_NO_PAD;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

const STATE_VERSION: u8 = 1;
const RAW_ENV_BEGIN: &str = "__MIMIR_ENV_BEGIN__";
const POWERSHELL_UTF8_PREFIX: &str = "try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}\ntry { $OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}\n";

/// Supported platform shell families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShellKind {
    Sh,
    Bash,
    Zsh,
    PowerShell,
    Cmd,
}

impl ShellKind {
    /// Returns the stable display name for this shell family.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sh => "sh",
            Self::Bash => "bash",
            Self::Zsh => "zsh",
            Self::PowerShell => "powershell",
            Self::Cmd => "cmd",
        }
    }
}

/// A concrete shell executable selected for command execution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetectedShell {
    pub kind: ShellKind,
    pub path: PathBuf,
}

impl DetectedShell {
    /// Creates a detected shell from a concrete path.
    #[must_use]
    pub fn new(kind: ShellKind, path: impl Into<PathBuf>) -> Self {
        Self {
            kind,
            path: path.into(),
        }
    }

    /// Returns a deterministic fallback for the current platform.
    #[must_use]
    pub fn fallback() -> Self {
        if cfg!(windows) {
            Self::new(ShellKind::Cmd, "cmd")
        } else {
            Self::new(ShellKind::Sh, "sh")
        }
    }

    /// Builds argv for a non-interactive shell invocation.
    #[must_use]
    pub fn command_args(&self, command: &str) -> Vec<String> {
        match self.kind {
            ShellKind::Sh | ShellKind::Bash | ShellKind::Zsh => {
                vec!["-c".to_string(), command.to_string()]
            }
            ShellKind::PowerShell => vec![
                "-NoLogo".to_string(),
                "-NoProfile".to_string(),
                "-NonInteractive".to_string(),
                "-Command".to_string(),
                command.to_string(),
            ],
            ShellKind::Cmd => vec!["/V:ON".to_string(), "/C".to_string(), command.to_string()],
        }
    }

    /// Returns the path rendered for metadata.
    #[must_use]
    pub fn path_display(&self) -> String {
        self.path.display().to_string()
    }
}

/// Detects the default platform shell for Mimir command execution.
#[must_use]
pub fn default_shell() -> DetectedShell {
    detect_default_shell().unwrap_or_else(DetectedShell::fallback)
}

fn detect_default_shell() -> Option<DetectedShell> {
    if cfg!(windows) {
        detect_windows_shell()
    } else {
        detect_posix_shell()
    }
}

fn detect_windows_shell() -> Option<DetectedShell> {
    which_shell("pwsh", ShellKind::PowerShell)
        .or_else(|| which_shell("pwsh.exe", ShellKind::PowerShell))
        .or_else(|| which_shell("powershell", ShellKind::PowerShell))
        .or_else(|| which_shell("powershell.exe", ShellKind::PowerShell))
        .or_else(detect_known_windows_shell)
        .or_else(|| which_shell("cmd", ShellKind::Cmd))
        .or_else(|| which_shell("cmd.exe", ShellKind::Cmd))
}

fn which_shell(program: &str, kind: ShellKind) -> Option<DetectedShell> {
    which::which(program)
        .ok()
        .map(|path| DetectedShell::new(kind, path))
}

fn detect_known_windows_shell() -> Option<DetectedShell> {
    known_windows_shell_candidates()
        .into_iter()
        .find_map(|(kind, path)| path.exists().then(|| DetectedShell::new(kind, path)))
}

fn known_windows_shell_candidates() -> Vec<(ShellKind, PathBuf)> {
    let mut candidates = Vec::new();
    for root in ["ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"] {
        if let Some(root) = std::env::var_os(root) {
            let root = PathBuf::from(root);
            candidates.push((
                ShellKind::PowerShell,
                root.join("PowerShell").join("7").join("pwsh.exe"),
            ));
            candidates.push((
                ShellKind::PowerShell,
                root.join("PowerShell").join("7-preview").join("pwsh.exe"),
            ));
        }
    }
    if let Some(root) = std::env::var_os("SystemRoot") {
        let root = PathBuf::from(root);
        candidates.push((
            ShellKind::PowerShell,
            root.join("System32")
                .join("WindowsPowerShell")
                .join("v1.0")
                .join("powershell.exe"),
        ));
        candidates.push((ShellKind::Cmd, root.join("System32").join("cmd.exe")));
    }
    candidates.push((
        ShellKind::PowerShell,
        PathBuf::from(r"C:\Program Files\PowerShell\7\pwsh.exe"),
    ));
    candidates.push((
        ShellKind::PowerShell,
        PathBuf::from(r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"),
    ));
    candidates.push((
        ShellKind::Cmd,
        PathBuf::from(r"C:\Windows\System32\cmd.exe"),
    ));
    candidates
}

fn detect_posix_shell() -> Option<DetectedShell> {
    std::env::var_os("SHELL")
        .and_then(|path| {
            let path = PathBuf::from(path);
            shell_kind_from_path(&path).map(|kind| DetectedShell::new(kind, path))
        })
        .or_else(|| which_posix_shell("bash", ShellKind::Bash))
        .or_else(|| which_posix_shell("zsh", ShellKind::Zsh))
        .or_else(|| which_posix_shell("sh", ShellKind::Sh))
}

fn which_posix_shell(program: &str, kind: ShellKind) -> Option<DetectedShell> {
    which::which(program)
        .ok()
        .map(|path| DetectedShell::new(kind, path))
}

fn shell_kind_from_path(path: &Path) -> Option<ShellKind> {
    let name = path.file_stem()?.to_string_lossy().to_ascii_lowercase();
    match name.as_str() {
        "sh" => Some(ShellKind::Sh),
        "bash" => Some(ShellKind::Bash),
        "zsh" => Some(ShellKind::Zsh),
        "pwsh" | "powershell" => Some(ShellKind::PowerShell),
        "cmd" => Some(ShellKind::Cmd),
        _ => None,
    }
}

/// Captured shell state emitted by a wrapped command.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShellStatePayload {
    pub version: u8,
    pub cwd: String,
    pub env: Vec<(String, String)>,
    #[serde(rename = "exitCode")]
    pub exit_code: i32,
}

impl ShellStatePayload {
    /// Creates a state payload with the current contract version.
    #[must_use]
    pub fn new(cwd: String, env: Vec<(String, String)>, exit_code: i32) -> Self {
        Self {
            version: STATE_VERSION,
            cwd,
            env,
            exit_code,
        }
    }
}

/// Private environment variable used to pass the state side-channel path to wrappers.
pub const STATE_FILE_ENV: &str = "MIMIR_INTERNAL_STATE_FILE";

/// Wraps a command so its final cwd, environment, and exit code are written privately.
#[must_use]
pub fn wrap_state_command(shell: ShellKind, command: &str) -> String {
    match shell {
        ShellKind::Sh | ShellKind::Bash | ShellKind::Zsh => wrap_posix(command),
        ShellKind::PowerShell => wrap_powershell(command),
        ShellKind::Cmd => wrap_cmd(command),
    }
}

/// Like [`wrap_state_command`], and also records the environment the command
/// starts with next to the state file, with the `.start` extension. A launcher
/// may start the command from its own base environment, so the final
/// environment alone cannot tell the command's exports from the launcher's.
/// Only POSIX shells record it; other shells keep the final environment only.
#[must_use]
pub fn wrap_launched_state_command(shell: ShellKind, command: &str) -> String {
    let wrapped = wrap_state_command(shell, command);
    match shell {
        ShellKind::Sh | ShellKind::Bash | ShellKind::Zsh => format!(
            r#"{{
printf 'cwd='
pwd
printf 'exitCode=0\n'
printf '{RAW_ENV_BEGIN}\n'
env
}} > "${{{STATE_FILE_ENV}}}.start"
{wrapped}"#
        ),
        ShellKind::PowerShell | ShellKind::Cmd => wrapped,
    }
}

/// Parses a state payload read from the private side-channel file.
#[must_use]
pub fn parse_state_payload(payload_text: &str) -> Option<ShellStatePayload> {
    parse_encoded_payload(payload_text).or_else(|| parse_raw_payload(payload_text))
}

fn parse_encoded_payload(payload_text: &str) -> Option<ShellStatePayload> {
    let encoded = payload_text
        .lines()
        .find(|line| !line.trim().is_empty())?
        .trim();
    let json = URL_SAFE_NO_PAD.decode(encoded.as_bytes()).ok()?;
    let payload: ShellStatePayload = serde_json::from_slice(&json).ok()?;
    (payload.version == STATE_VERSION).then_some(payload)
}

fn parse_raw_payload(payload_text: &str) -> Option<ShellStatePayload> {
    let mut cwd = None;
    let mut exit_code = None;
    let mut env = Vec::new();
    let mut in_env = false;
    for line in payload_text.lines().map(|line| line.trim_end_matches('\r')) {
        if line == RAW_ENV_BEGIN {
            in_env = true;
            continue;
        }
        if in_env {
            if let Some((key, value)) = line.split_once('=') {
                env.push((key.to_string(), value.to_string()));
            }
            continue;
        }
        if let Some(value) = line.strip_prefix("cwd=") {
            cwd = Some(value.to_string());
        } else if let Some(value) = line.strip_prefix("exitCode=") {
            exit_code = value.trim().parse::<i32>().ok();
        }
    }
    Some(ShellStatePayload::new(cwd?, env, exit_code?))
}

fn wrap_posix(command: &str) -> String {
    format!(
        r#"__mimir_state_file=${{{STATE_FILE_ENV}}}
unset {STATE_FILE_ENV}
__mimir_user_command() {{
{command}
}}
__mimir_user_command
__mimir_exit=$?
{{
printf 'cwd='
pwd
printf 'exitCode=%s\n' "$__mimir_exit"
printf '{RAW_ENV_BEGIN}\n'
env
}} > "$__mimir_state_file"
exit $__mimir_exit"#
    )
}

fn wrap_powershell(command: &str) -> String {
    // Native completion writes LASTEXITCODE. Snapshot errors at that write, not
    // block entry, so earlier handled/cmdlet errors cannot taint a final native exit.
    // The observer is owned by this invocation and removed without touching others.
    format!(
        r"{POWERSHELL_UTF8_PREFIX}$__mimir_state_file = [string]$env:{STATE_FILE_ENV}
Remove-Item Env:{STATE_FILE_ENV} -ErrorAction SilentlyContinue
$__mimir_exit = 0
$__mimir_success = $true
$__mimir_status_watch = $null
try {{
    $global:__mimir_error_count = $global:Error.Count
    $global:__mimir_error_head = if ($global:Error.Count -gt 0) {{ $global:Error[0] }} else {{ $null }}
    $global:LASTEXITCODE = $null
    $__mimir_status_watch = Set-PSBreakpoint -Variable LASTEXITCODE -Mode Write -Action {{
        $global:__mimir_error_count = $global:Error.Count
        $global:__mimir_error_head = if ($global:Error.Count -gt 0) {{ $global:Error[0] }} else {{ $null }}
    }}
    & {{
{command}
        Set-Variable -Name __mimir_success -Scope 1 -Value $?
    }}
    $__mimir_native_exit = $global:LASTEXITCODE
    $__mimir_powershell_error = ($global:Error.Count -gt $global:__mimir_error_count) -or ($global:Error.Count -gt 0 -and -not [object]::ReferenceEquals($global:Error[0], $global:__mimir_error_head))
    if (-not $__mimir_success -and -not $__mimir_powershell_error -and $null -ne $__mimir_native_exit) {{
        $__mimir_exit = [int]$__mimir_native_exit
    }} elseif (-not $__mimir_success) {{
        $__mimir_exit = 1
    }} else {{
        $__mimir_exit = 0
    }}
}} catch {{
    Write-Error $_
    $__mimir_exit = 1
}} finally {{
    if ($null -ne $__mimir_status_watch) {{
        Remove-PSBreakpoint -Breakpoint $__mimir_status_watch -ErrorAction SilentlyContinue
    }}
}}
$__mimir_env = @(Get-ChildItem Env: | Sort-Object Name | ForEach-Object {{ ,@($_.Name, [string]$_.Value) }})
$__mimir_state = [ordered]@{{ version = 1; cwd = (Get-Location).ProviderPath; env = $__mimir_env; exitCode = $__mimir_exit }}
$__mimir_json = $__mimir_state | ConvertTo-Json -Compress -Depth 6
$__mimir_b64 = [Convert]::ToBase64String([System.Text.Encoding]::UTF8.GetBytes($__mimir_json)).TrimEnd('=').Replace('+', '-').Replace('/', '_')
[System.IO.File]::WriteAllText($__mimir_state_file, $__mimir_b64, [System.Text.UTF8Encoding]::new($false))
exit $__mimir_exit"
    )
}

fn wrap_cmd(command: &str) -> String {
    format!(
        r#"set "__mimir_state_file=!{STATE_FILE_ENV}!"
set "{STATE_FILE_ENV}="
{command}
set "__mimir_exit=!ERRORLEVEL!"
(
echo cwd=!CD!
echo exitCode=!__mimir_exit!
echo {RAW_ENV_BEGIN}
set
) > "!__mimir_state_file!"
exit /B !__mimir_exit!"#
    )
}
