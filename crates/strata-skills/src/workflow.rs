//! The content-workflow skills (filled in by a later change).

pub static SKILLS: &[crate::skills::Skill] = &[];
pub const TOOL_NAMES: &[&str] = &[];

pub fn schemas() -> Vec<serde_json::Value> {
    vec![]
}

/// The workflow tools that need no web (offered without web tools).
pub const OFFLINE: &[&str] = &[];
