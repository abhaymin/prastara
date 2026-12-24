//! Prastara's skills and the deterministic helpers behind them.
//!
//! A skill is a block of instructions the server attaches to a chat or an agent run (by name, or picked by topic) plus
//! the tools that go with it. The tools here are pure: they take text or JSON and give JSON, with no network. The
//! server (am2strata's skill_tools.rs) offers them to its models, its MCP endpoint, the web app and the CLI, and runs
//! the network ones (research, outliers, fact-check) by driving its generic web search, fetch and browser tools.
//!
//! Adapted from open-source work, each under its own licence (licenses/, NOTICE in the repository root):
//! hallmark (MIT), humanizer (MIT), impeccable (Apache-2.0), diagram-design (MIT), last30days (MIT) and the ideas of
//! Scrapling (BSD-3-Clause). The code is Prastara's own; the skill texts are the upstream texts with a Prastara preamble.

pub mod design_audit;
pub mod diagram;
pub mod extract;
pub mod humanize;
pub mod impeccable_registry;
pub mod polite;
pub mod research;
pub mod skills;
pub mod tools;
pub mod workflow;
