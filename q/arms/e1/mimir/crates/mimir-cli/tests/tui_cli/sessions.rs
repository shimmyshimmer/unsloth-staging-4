// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use super::process::{CTRL_C, ENTER, ProcessSandbox, PtyProcess};

#[test]
fn offline_session_switch_survives_overlay_and_resize() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .unwrap();
    let socket = runtime.block_on(async {
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        socket
    });
    let sandbox = ProcessSandbox::offline(&format!("http://{}/v1", socket.local_addr().unwrap()));
    let session_dir = sandbox
        .agent_dir()
        .join("sessions")
        .join(mimir_memory::sanitize_session_cwd(sandbox.project()));
    let memory = mimir_memory::JsonlSessionStore::with_cwd(session_dir, sandbox.project());
    runtime
        .block_on(memory.append_entries(
            "offline-restore",
            mimir_memory::SessionAppendParent::Active,
            &[
                mimir_memory::SessionAppendItem::Message(mimir_types::Message::user(
                    "Saved offline request",
                )),
                mimir_memory::SessionAppendItem::Message(mimir_types::Message::assistant(
                    "OFFLINE_RESTORED_ONCE",
                )),
            ],
        ))
        .unwrap();

    let mut tui = PtyProcess::spawn(&sandbox, &["--no-approve"], 30, 100);
    tui.wait_for_screen("offline");
    tui.type_text("/sessions");
    tui.send(ENTER);
    tui.wait_for_screen("Saved offline request");
    let original = tui.screen();
    let title_row = original
        .lines()
        .position(|line| line.contains("Sessions"))
        .unwrap();
    tui.resize(40, 120);
    tui.wait_until(
        |screen| {
            screen.contains("Saved offline request")
                && screen
                    .lines()
                    .position(|line| line.contains("Sessions"))
                    .is_some_and(|row| row != title_row)
        },
        "session overlay moved to the resized geometry",
    );
    tui.send(ENTER);
    let restored = tui.wait_until(
        |screen| screen.contains("OFFLINE_RESTORED_ONCE") && !screen.contains("Sessions"),
        "actual offline session attachment",
    );
    assert_eq!(
        restored.matches("OFFLINE_RESTORED_ONCE").count(),
        1,
        "{restored}"
    );
    assert!(restored.contains("offline"), "{restored}");
    assert!(!restored.contains("Could not finish loading"), "{restored}");
    eprintln!("offline restored terminal frame:\n{restored}");

    tui.send(CTRL_C);
    tui.send(CTRL_C);
    let output = tui.finish();
    assert!(!output.contains("did not settle"), "{output}");
    assert!(!output.contains("cleanup timed out"), "{output}");
}
