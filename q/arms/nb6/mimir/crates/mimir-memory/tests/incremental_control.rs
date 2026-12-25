// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

use mimir_memory::{
    JsonlSessionStore, SessionAppendItem, SessionAppendParent, SessionControlSnapshot,
    SessionLeafTarget,
};
use mimir_types::{Message, metrics};

#[tokio::test]
async fn repeated_control_reads_and_linear_appends_do_not_rescan_history() {
    let temp = tempfile::tempdir().unwrap();
    let store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let journal = store
        .append_entries(
            "saved",
            SessionAppendParent::Active,
            &(0..256)
                .map(|i| SessionAppendItem::Message(Message::user(format!("request {i}"))))
                .collect::<Vec<_>>(),
        )
        .await
        .unwrap();
    let before = metrics::snapshot();
    let initial = store.control_state("saved").await.unwrap();
    let cold_work = metrics::snapshot().jsonl_control_entries - before.jsonl_control_entries;
    let before = metrics::snapshot();
    assert_eq!(store.control_state("saved").await.unwrap(), initial);
    let repeat_work = metrics::snapshot().jsonl_control_entries - before.jsonl_control_entries;
    eprintln!("control initial_entries={cold_work} repeated_entries={repeat_work}");
    assert_eq!(
        repeat_work, 0,
        "an unchanged state read must reuse the reduced state"
    );
    // Only the newest entry time moves; compare everything else unchanged.
    let without_time = |state: SessionControlSnapshot| SessionControlSnapshot {
        updated_at: initial.updated_at,
        ..state
    };
    tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    let before = metrics::snapshot();
    store
        .append_entries(
            "saved",
            SessionAppendParent::Active,
            &[SessionAppendItem::Message(Message::assistant("answer"))],
        )
        .await
        .unwrap();
    let appended = store.control_state("saved").await.unwrap();
    assert!(
        appended.updated_at > initial.updated_at,
        "an append moves updated_at"
    );
    assert_eq!(without_time(appended), initial);
    let append_work = metrics::snapshot().jsonl_control_entries - before.jsonl_control_entries;
    eprintln!("control appended_entries=1 reduced_entries={append_work}");
    assert_eq!(append_work, 1);
    store
        .move_active_leaf(
            "saved",
            SessionLeafTarget::entry(&journal.entry_ids[1]),
            None,
        )
        .await
        .unwrap();
    let moved = store.control_state("saved").await.unwrap();
    assert!(moved.updated_at.is_some() && moved.updated_at <= initial.updated_at);
    assert_eq!(without_time(moved.clone()), initial);
    let before = metrics::snapshot();
    assert_eq!(store.control_state("saved").await.unwrap(), moved);
    assert_eq!(
        metrics::snapshot().jsonl_control_entries - before.jsonl_control_entries,
        0
    );
}

#[tokio::test]
async fn the_latest_plan_counts_each_document_proposed_for_it() {
    use mimir_memory::{PlanLifecycleStatus as Status, SessionPlanLifecycle};
    let temp = tempfile::tempdir().unwrap();
    let store = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    let lifecycle = |plan: &str, status, fingerprint: char| {
        SessionAppendItem::PlanLifecycle(SessionPlanLifecycle {
            artifact: mimir_types::PlanArtifactIdentity::new(plan, plan, plan),
            status,
            fingerprint: fingerprint.to_string().repeat(64),
            markdown: Some(format!("# {plan}")),
        })
    };
    let version = async |store: &JsonlSessionStore| {
        store
            .control_state("plans")
            .await
            .unwrap()
            .latest_plan_version
    };
    assert_eq!(version(&store).await, 0, "no plan yet");
    for (item, expected) in [
        (lifecycle("first", Status::ReviewPending, 'a'), 1),
        (lifecycle("first", Status::ReviewPending, 'b'), 2),
        (lifecycle("first", Status::ReviewPending, 'b'), 2),
        (lifecycle("first", Status::Accepted, 'b'), 2),
        (lifecycle("second", Status::ReviewPending, 'c'), 1),
        (lifecycle("second", Status::ReviewPending, 'd'), 2),
    ] {
        store
            .append_entries("plans", SessionAppendParent::Active, &[item])
            .await
            .unwrap();
        assert_eq!(version(&store).await, expected, "after each append");
    }
    let reopened = JsonlSessionStore::with_cwd(temp.path(), "/workspace/app");
    assert_eq!(version(&reopened).await, 2, "a cold read agrees");
    let target = reopened.active_leaf_target("plans").await.unwrap();
    let projection = reopened.project_session("plans", target).await.unwrap();
    assert_eq!(projection.control_state().latest_plan_version, 2);
}
