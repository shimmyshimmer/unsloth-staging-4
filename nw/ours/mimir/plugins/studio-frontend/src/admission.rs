// SPDX-License-Identifier: AGPL-3.0-only
// Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0
// Modified for Studio on 2026-12-23. The copyright above covers Unsloth's contributions only.

//! Warning-only admission using native canonical identity and current native state.
use crate::protocol::Error;
use mimir_plugin_sdk::raw::session_control as api;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct Overlap {
    pub cwd: String,
    pub conversations: Vec<Conversation>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Conversation {
    pub id: String,
}

impl Overlap {
    pub fn new(target: &api::ViewState) -> Self {
        Self {
            cwd: target.info.cwd.clone(),
            conversations: Vec::new(),
        }
    }

    pub fn include(&mut self, target_id: &str, other: &api::ViewState) {
        if other.info.id != target_id
            && other.info.cwd == self.cwd
            && (other.active_request.is_some()
                || !other.user_requests.is_empty()
                || other.requests.iter().any(|request| {
                    matches!(
                        request.status,
                        api::RequestStatus::Queued | api::RequestStatus::Running
                    )
                }))
        {
            self.conversations.push(Conversation {
                id: other.info.id.clone(),
            });
        }
    }

    pub fn check(self) -> Result<(), Error> {
        if self.conversations.is_empty() {
            Ok(())
        } else {
            Err(Error {
                code: "overlap_required",
                message: "Another conversation is working in this project folder. Confirm overlap before starting.".into(),
                overlap: Some(self),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn state(id: &str, cwd: &str) -> api::ViewState {
        serde_json::from_value(json!({
            "info":{"id":id,"cwd":cwd,"title":null,"live":true},
            "configuration":{"provider":null,"model":null,"reasoning":null,"mode":"build"},
            "active_request":null,"requests":[],"plan":null,"goal":null,"user_requests":[],
            "goal_controls":{"revision":"fixture-revision","actions":[]}
        }))
        .unwrap()
    }

    #[test]
    fn queued_running_and_pending_questions_warn_but_terminal_requests_do_not() {
        let target = state("target", "/project");
        for status in [
            api::RequestStatus::Queued,
            api::RequestStatus::Running,
            api::RequestStatus::Completed,
            api::RequestStatus::Cancelled,
            api::RequestStatus::Failed,
            api::RequestStatus::Interrupted,
        ] {
            let busy = matches!(
                status,
                api::RequestStatus::Queued | api::RequestStatus::Running
            );
            let mut other = state("other", "/project");
            other.requests.push(api::RequestInfo {
                id: "request".into(),
                status,
                submission_key: None,
            });
            let mut overlap = Overlap::new(&target);
            overlap.include("target", &other);
            assert_eq!(overlap.check().is_err(), busy);
        }
        let mut value = serde_json::to_value(state("other", "/project")).unwrap();
        value["user_requests"] = json!([{"request":{"id":"question","questions":[]},"source":{"child":{"handle":"child","attempt":1}}}]);
        let other = serde_json::from_value(value).unwrap();
        let mut overlap = Overlap::new(&target);
        overlap.include("target", &other);
        assert!(overlap.check().is_err());
    }
}
