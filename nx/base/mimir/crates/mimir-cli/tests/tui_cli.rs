// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

#[path = "support/process.rs"]
mod process;

#[path = "tui_cli/sessions.rs"]
mod sessions;

use process::{CTRL_C, ProcessSandbox, PtyAction, PtyProcess};

#[test]
fn tui_renders_a_fresh_session_at_representative_sizes_and_settles_on_quit() {
    let sandbox = ProcessSandbox::offline("http://127.0.0.1:1/v1");
    sandbox.install_invalid_plugin("com.example.first");
    sandbox.install_invalid_plugin("com.example.second");

    let mut tui = PtyProcess::spawn(&sandbox, &[], 30, 100);
    tui.execute(&[
        PtyAction::WaitFor("offline"),
        // Plugin diagnostics stay out of the transcript, each counted once.
        PtyAction::WaitFor("⚠ 2 warnings · F2"),
        PtyAction::Key(b"\x1bOQ"),
        // F2 shows them one at a time in place of the composer; → pages.
        PtyAction::WaitFor("com.example.first"),
        PtyAction::AssertScreen("Warnings · 1 of 2"),
        PtyAction::Key(b"\x1b[C"),
        PtyAction::WaitFor("com.example.second"),
        PtyAction::Key(b"\x1b"),
        PtyAction::Resize { rows: 24, cols: 80 },
        PtyAction::WaitFor("offline"),
        PtyAction::Resize { rows: 12, cols: 40 },
        PtyAction::WaitFor("offline"),
        PtyAction::Resize {
            rows: 40,
            cols: 140,
        },
        PtyAction::WaitFor("offline"),
    ]);
    let screen = tui.screen();
    assert!(
        screen.contains("offline"),
        "configured model missing:\n{screen}"
    );

    tui.send(CTRL_C);
    // A second Ctrl-C confirms quit if the first one only dismisses transient UI.
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(
        !output.contains("did not settle"),
        "TUI cleanup failed: {output}"
    );
    assert!(
        !output.contains("cleanup timed out"),
        "TUI cleanup timed out: {output}"
    );
}
