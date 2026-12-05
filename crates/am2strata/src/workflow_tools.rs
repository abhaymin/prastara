//! The content-workflow tools (filled in by a later change).

use crate::skill_tools::SkillServer;
use serde_json::Value;
use std::sync::Arc;
use std::time::Instant;

pub async fn call(_s: &SkillServer, _mgr: &Arc<crate::manager::Manager>, name: &str, _args: &Value, t0: Instant) -> Value {
    strata_skills::tools::result(false, format!("{name} is not available"), None, t0)
}

/// The workflow's settings as the Skills tab shows them.
pub fn status(_s: &SkillServer) -> Value {
    serde_json::json!({})
}
