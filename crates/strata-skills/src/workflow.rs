//! The content-workflow skills: find outlier videos in a niche, pick today's piece, fact-check a script, review a
//! contact sheet's frames, gate each publish on the owner's yes, and draft replies to comments for review. Generic:
//! the niche lanes, the weekly rhythm, the channels and every data path are the run config's (`skills.workflow`), never
//! this code's. The tools drive the server's generic browser, web search and fetch; nothing here posts or publishes.
//! (The stages follow a common content-agent outline; the text and code are Prastara's own.)
//!
//! This file is the pure half: parsing view counts and durations, the outlier rule, the topic proposal, the claim
//! extraction and the health-claim rule. workflow_tools.rs in am2strata runs the browser and the files.

use crate::skills::Skill;
use regex::Regex;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::OnceLock;

pub const TOOL_NAMES: &[&str] = &["outlier_research", "topic_pick", "fact_check", "frame_review", "comments_read", "reply_drafts_save", "piece_status"];
/// The workflow tools that need no web search or fetch (offered without web tools).
pub const OFFLINE: &[&str] = &["topic_pick", "frame_review", "reply_drafts_save", "piece_status"];

const OUTLIER_TEXT: &str = "\
# Outlier research

Find videos in the configured niche lanes that did far better than their channel usually does, so their openings can
go into the hook bank. Call `outlier_research` (optionally with one lane): it drives the server's browser (not signed
in) to YouTube's public search and channel pages, reads the public view counts, compares each video with the median of
its channel's recent videos of the same kind (Shorts with Shorts, long with long) and keeps those at or above the
configured multiple (3x by default). It writes the outliers file in the format the hook bank's `add` command reads
({title, channel, views, multiple, seconds, id}) and returns where it wrote it.

Rules: read only public pages; never sign in, like, comment or subscribe; one lane at a time (the browser is spaced
between pages). A channel with fewer than three comparable videos has no median and is left out, not guessed.
After it runs, say which lanes it covered, how many outliers it found and the three strongest, with their multiples.";

const TOPIC_TEXT: &str = "\
# Topic pick

Propose today's piece. Call `topic_pick`: it reads the content map (including queued remixes of past hits), the
lessons from flops, the latest outliers, the hook bank and the weekly rhythm, and proposes one piece for today's slot
with a hook from the bank, never a topic already made. It only proposes; it changes no file and marks no hook used.

Present the proposal in a few lines: the slot (day and kind), the topic, the hook and why (the remix's proof or the
outlier's multiple), the lessons it respects, and one alternative. If the rhythm says the day is for channel care,
say so instead of inventing a piece. The owner decides; never start making it unless asked.";

const FACT_TEXT: &str = "\
# Fact-check

Check every factual claim in a script before it is voiced. Call `fact_check` with the script (a JSON with `lines`, or
plain text): it lists each claim, flags anything that breaks the health rule at once, and gives the web results found
for each claim. Then, for every claim, read the strongest source or two (`fetch_url`) and mark it:
- ok: two independent sources support it (cite both);
- unsupported: nothing found says so (soften it or cut it);
- wrong: a source says otherwise (fix it to what the source says, and cite it).

The health rule is absolute: no health or medical claims of any kind. Music and sound are described only as
entertainment (for example \"for relaxation and focus\"). Never say a sound, a breath or a song treats, heals, cures, lowers stress,
helps sleep disorders, anxiety or any condition, or that research proves it does.

If any claim is wrong or breaks the health rule (a major flag), rewrite those lines and run `fact_check` again on the
rewrite, with `round` 2, then 3. After two rewrites, stop: report what is still flagged and why, and do not voice it.
End with a table: claim, verdict, sources.";

const FRAME_TEXT: &str = "\
# Frame review

Review a video's contact sheet (the pre-upload check's grid of frames with timestamps) for what a person would reject.
Call `frame_review` with the sheet's path: the local vision model lists broken or ugly frames (glitches, smears, warped
hands or objects, frames cut mid-transition), burned-in text with errors (misspellings, garbled letters, text cut off)
and anything that looks like a realistic person (the rule is no realistic people). Report its findings by timestamp,
most serious first. Report only: change nothing, re-render nothing. If it finds nothing, say the sheet passed this
look, not that the video is perfect.";

const REPLY_TEXT: &str = "\
# Reply drafts

Draft replies to new comments on the owner's videos, for the owner to review. Call `comments_read`: it opens the
comments page of the configured channels in the owner's own browser (already signed in) and reads the newest comments,
without clicking anything that posts or changes. Then draft one reply per comment that deserves one, in the owner's
voice (the voice notes come with the comments): short, warm, specific to what the commenter said, no hashtags, no
links unless the comment asks, and never a health or medical claim. Skip spam and abuse (list them as skipped).
Save the drafts with `reply_drafts_save` into the review list. Never post a reply: posting is a separate action the
owner takes after reviewing.";

pub static SKILLS: &[Skill] = &[
    Skill { name: "outlier-research", title: "Outlier research: videos that beat their channel", summary: "Find videos at 3x or more of their channel's median in the configured niche lanes, for the hook bank.",
        source: "Prastara", licence: "MIT", topics: &["outlier", "outliers", "hook bank", "what is working in", "viral in my niche"],
        tools: &["outlier_research"], preamble: "", body: OUTLIER_TEXT, parts: &[] },
    Skill { name: "topic-pick", title: "Topic pick: propose today's piece", summary: "Propose today's piece from the rhythm, remixes, lessons, outliers and the hook bank, never repeating a made topic.",
        source: "Prastara", licence: "MIT", topics: &["what should i make", "today's piece", "todays piece", "next video", "topic for today", "content plan"],
        tools: &["topic_pick"], preamble: "", body: TOPIC_TEXT, parts: &[] },
    Skill { name: "fact-check", title: "Fact-check a script", summary: "Extract each claim, search it, mark ok / unsupported / wrong with sources; no health claims; at most two rewrites.",
        source: "Prastara", licence: "MIT", topics: &["fact-check", "fact check", "check the script", "check facts", "verify claims"],
        tools: &["fact_check", "web_search", "fetch_url"], preamble: "", body: FACT_TEXT, parts: &[] },
    Skill { name: "frame-review", title: "Frame review of a contact sheet", summary: "The local vision model lists broken frames, text errors and realistic people on a contact sheet; report only.",
        source: "Prastara", licence: "MIT", topics: &["contact sheet", "frame review", "check the frames", "review frames"],
        tools: &["frame_review"], preamble: "", body: FRAME_TEXT, parts: &[] },
    Skill { name: "reply-drafts", title: "Reply drafts for comments", summary: "Read new comments in the owner's signed-in browser and draft replies in their voice into a review list; never posts.",
        source: "Prastara", licence: "MIT", topics: &["reply to comments", "comment replies", "draft replies", "new comments"],
        tools: &["comments_read", "reply_drafts_save"], preamble: "", body: REPLY_TEXT, parts: &[] },
];

pub fn schemas() -> Vec<Value> {
    vec![
        json!({"name": "outlier_research", "description": "Find videos in the configured niche lanes at or above the outlier multiple (default 3x) of their channel's \
             median views, reading YouTube's public pages with the server's browser (not signed in, spaced). Writes the outliers file the hook bank reads.",
            "parameters": {"type": "object", "properties": {
                "lane": {"type": "string", "description": "optional: only this lane (a name from the configured lanes)"},
                "channels_per_lane": {"type": "integer", "description": "channels to compare per lane (default 5, at most 12)"}}}}),
        json!({"name": "topic_pick", "description": "Propose today's piece (slot, topic, hook, reasons, an alternative) from the weekly rhythm, the content map's \
             remixes, the lessons, the outliers and the hook bank; never a topic already made. Changes nothing.",
            "parameters": {"type": "object", "properties": {
                "day": {"type": "string", "description": "optional: Mon..Sun instead of today"}}}}),
        json!({"name": "fact_check", "description": "List the factual claims of a script (JSON with lines, or text), flag health or medical claims, and give web \
             results for each claim to judge it ok / unsupported / wrong. Follow the fact-check skill: at most two rewrites.",
            "parameters": {"type": "object", "properties": {
                "script": {"description": "the script: a JSON object with lines, or its text"},
                "path": {"type": "string", "description": "or a script file inside the configured folders"},
                "round": {"type": "integer", "description": "1 for the first check, 2 and 3 after rewrites (it stops after 3)"},
                "search": {"type": "boolean", "description": "search the web for each claim (default true)"}}}}),
        json!({"name": "frame_review", "description": "Ask the local vision model to review a contact sheet image (the pre-upload check's frame grid): broken or \
             ugly frames, burned-in text errors, realistic people. Reports only.",
            "parameters": {"type": "object", "properties": {
                "sheet": {"type": "string", "description": "the contact sheet's path (inside the configured folders)"}}, "required": ["sheet"]}}),
        json!({"name": "comments_read", "description": "Read the newest comments on the configured channels' videos in the owner's signed-in browser (read only: \
             nothing is clicked that posts or changes). Returns them with the owner's voice notes, for drafting replies.",
            "parameters": {"type": "object", "properties": {
                "limit": {"type": "integer", "description": "most comments (default 30)"}}}}),
        json!({"name": "reply_drafts_save", "description": "Save drafted replies into the owner's review list (never posts). Each draft: comment_id or the \
             comment's text, video, author, comment, reply.",
            "parameters": {"type": "object", "properties": {
                "drafts": {"type": "array", "items": {"type": "object", "properties": {
                    "comment_id": {"type": "string"}, "video": {"type": "string"}, "author": {"type": "string"},
                    "comment": {"type": "string"}, "reply": {"type": "string"}}, "required": ["comment", "reply"]}},
                "skipped": {"type": "array", "items": {"type": "string"}, "description": "comments left out (spam, abuse), briefly"}}, "required": ["drafts"]}}),
        json!({"name": "piece_status", "description": "The ready pieces and the owner's decision on each (approved for its one publish, edit requested with \
             notes, or waiting). Read only: only the owner approves, in the web app.",
            "parameters": {"type": "object", "properties": {"piece": {"type": "string", "description": "optional: one piece's id"}}}}),
    ]
}

// ------------------------------------------------------------------------------------------ YouTube page text

/// "1.2M views", "12K", "3,456 views", "No views" -> a count.
pub fn parse_count(s: &str) -> Option<u64> {
    let t = s.to_lowercase();
    if t.contains("no views") { return Some(0); }
    static R: OnceLock<Regex> = OnceLock::new();
    let r = R.get_or_init(|| Regex::new(r"(\d[\d,.]*)\s*([kmb])?\b").unwrap());
    let c = r.captures(&t)?;
    let num = &c[1];
    let mult = match c.get(2).map(|m| m.as_str()) { Some("k") => 1e3, Some("m") => 1e6, Some("b") => 1e9, _ => 1.0 };
    let n: f64 = if mult > 1.0 { num.replace(',', "").parse().ok()? } else { num.replace([',', '.'], "").parse().ok()? };
    Some((n * mult).round() as u64)
}

/// "12:34" / "1:02:03" -> seconds.
pub fn parse_duration(s: &str) -> Option<u64> {
    let parts: Vec<u64> = s.trim().split(':').map(|p| p.trim().parse().ok()).collect::<Option<Vec<_>>>()?;
    if parts.is_empty() || parts.len() > 3 { return None; }
    Some(parts.iter().fold(0, |acc, p| acc * 60 + p))
}

/// A video's id and kind ("short" or "long") from its link.
pub fn video_ref(href: &str) -> Option<(String, &'static str)> {
    if let Some(i) = href.find("/shorts/") {
        let id: String = href[i + 8..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').collect();
        return (!id.is_empty()).then_some((id, "short"));
    }
    let i = href.find("v=")?;
    let id: String = href[i + 2..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').collect();
    (!id.is_empty()).then_some((id, "long"))
}

/// One video read from a page.
#[derive(Debug, Clone, PartialEq)]
pub struct Video {
    pub id: String,
    pub kind: &'static str,
    pub title: String,
    pub channel: String,
    /// the channel's address (its @handle page), when the page showed it
    pub channel_url: String,
    pub views: u64,
    pub seconds: Option<u64>,
    pub lane: String,
}

/// The rows browser_extract gave for a search or channel page -> videos. Rows have `href`, `title`, `meta` (the line
/// with the views) and optionally `channel`, `channel_href`, `duration`, `views`.
pub fn videos_from_rows(rows: &[Value], lane: &str, channel: Option<(&str, &str)>) -> Vec<Video> {
    rows.iter().filter_map(|r| {
        let href = r["href"].as_str()?;
        let (id, kind) = video_ref(href)?;
        let views_text = r["views"].as_str().filter(|v| !v.is_empty()).or(r["meta"].as_str()).unwrap_or("");
        let views = views_text.split(['\u{2022}', '\n', '|']).find(|p| p.to_lowercase().contains("view")).and_then(parse_count)?;
        let (ch, ch_url) = match channel {
            Some((n, u)) => (n.to_string(), u.to_string()),
            None => (r["channel"].as_str().unwrap_or("").trim().to_string(), r["channel_href"].as_str().unwrap_or("").to_string()),
        };
        Some(Video { id, kind, title: r["title"].as_str().unwrap_or("").trim().to_string(), channel: ch, channel_url: ch_url, views,
                     seconds: r["duration"].as_str().and_then(parse_duration), lane: lane.to_string() })
    }).collect()
}

pub fn median(v: &mut [u64]) -> Option<f64> {
    if v.is_empty() { return None; }
    v.sort_unstable();
    let n = v.len();
    Some(if n % 2 == 1 { v[n / 2] as f64 } else { (v[n / 2 - 1] + v[n / 2]) as f64 / 2.0 })
}

/// The outliers: each candidate at `multiple` or more of its channel's median for its kind (the channel's own videos
/// of that kind, at least three). In the hook bank's `add` format, plus lane, kind and url.
pub fn outliers(candidates: &[Video], channel_videos: &HashMap<String, Vec<Video>>, multiple: f64) -> Vec<Value> {
    let mut seen = std::collections::HashSet::new();
    let mut out: Vec<Value> = candidates.iter().filter(|c| seen.insert(c.id.clone())).filter_map(|c| {
        let mut peers: Vec<u64> = channel_videos.get(&c.channel)?.iter().filter(|v| v.kind == c.kind && v.id != c.id).map(|v| v.views).collect();
        if peers.len() < 3 { return None; }
        let m = median(&mut peers)?.max(1.0);
        let x = c.views as f64 / m;
        (x >= multiple).then(|| json!({"title": c.title, "channel": c.channel, "views": c.views, "multiple": (x * 10.0).round() / 10.0,
            "seconds": c.seconds, "id": c.id, "kind": c.kind, "lane": c.lane,
            "url": if c.kind == "short" { format!("https://www.youtube.com/shorts/{}", c.id) } else { format!("https://www.youtube.com/watch?v={}", c.id) }}))
    }).collect();
    out.sort_by(|a, b| b["multiple"].as_f64().partial_cmp(&a["multiple"].as_f64()).unwrap_or(std::cmp::Ordering::Equal));
    out
}

// ------------------------------------------------------------------------------------------------ topic pick

fn words(s: &str) -> Vec<String> {
    const STOP: &[&str] = &["the", "and", "for", "with", "this", "that", "your", "you", "from", "into", "how", "what", "why", "a", "an", "of", "to", "in", "on", "is"];
    s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 1 && !STOP.contains(w)).map(str::to_string).collect()
}

/// How alike two topics are (0..1): shared meaningful words over the smaller set.
pub fn topic_overlap(a: &str, b: &str) -> f64 {
    let (wa, wb) = (words(a), words(b));
    if wa.is_empty() || wb.is_empty() { return 0.0; }
    let shared = wa.iter().filter(|w| wb.contains(w)).count() as f64;
    shared / wa.len().min(wb.len()) as f64
}

const DAYS: [&str; 7] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

/// The weekday name of a unix time (UTC).
pub fn weekday(t: i64) -> &'static str {
    // 1970-01-01 was a Thursday
    DAYS[((t.div_euclid(86_400) + 3).rem_euclid(7)) as usize]
}

/// The rhythm's entry for a day: the config gives {"Mon": "...", ...} or [{"day": "Tue, Thu", "piece": "..."}].
pub fn slot_for(rhythm: &Value, day: &str) -> Option<String> {
    let d = day.get(..3).unwrap_or(day).to_lowercase();
    if let Some(o) = rhythm.as_object() {
        return o.iter().find(|(k, _)| k.to_lowercase().contains(&d)).and_then(|(_, v)| v.as_str().map(str::to_string));
    }
    rhythm.as_array()?.iter().find(|e| e["day"].as_str().unwrap_or("").to_lowercase().contains(&d)).and_then(|e| e["piece"].as_str().map(str::to_string))
}

/// The proposal: {day, slot, care_day, pick: {topic, kind, lane, hook, why}, alternative, lessons, made_count}.
/// `inputs`: {today (unix), rhythm, content_map, lessons, outliers, hook_bank, posted, lanes, made_titles}.
pub fn propose(inputs: &Value, day: &str) -> Value {
    let slot = slot_for(&inputs["rhythm"], day);
    let slot_l = slot.clone().unwrap_or_default().to_lowercase();
    let care = slot_l.contains("care");
    // made topics: posted titles, content-map entries that were made, and any extra titles given
    let mut made: Vec<String> = inputs["posted"].as_array().into_iter().flatten().filter_map(|p| p["title"].as_str().map(str::to_string)).collect();
    made.extend(inputs["content_map"].as_array().into_iter().flatten().filter(|c| matches!(c["status"].as_str(), Some("made" | "done" | "posted")))
        .filter_map(|c| c["topic"].as_str().or(c["title"].as_str()).map(str::to_string)));
    made.extend(inputs["made_titles"].as_array().into_iter().flatten().filter_map(|t| t.as_str().map(str::to_string)));
    let is_made = |t: &str| made.iter().any(|m| topic_overlap(t, m) >= 0.75);
    let kind = if slot_l.contains("short") { "short" } else { "long" };
    // the lane due: the configured lane least present in what was made
    let lanes: Vec<String> = inputs["lanes"].as_array().into_iter().flatten().filter_map(|l| l["name"].as_str().or(l.as_str()).map(str::to_string)).collect();
    let lane_due = lanes.iter().min_by_key(|l| made.iter().filter(|m| topic_overlap(l, m) >= 0.5).count()).cloned();
    // hooks: safe, not used in the last 21 days, best proof first
    let today_days = inputs["today"].as_i64().unwrap_or(0).div_euclid(86_400);
    let recent = |h: &Value| h["used"].as_array().into_iter().flatten().filter_map(|u| u.as_str()).filter_map(crate::research::parse_iso)
        .any(|t| today_days - t.div_euclid(86_400) < 21);
    let mut hooks: Vec<&Value> = inputs["hook_bank"].as_array().into_iter().flatten().filter(|h| h["safe"] != false && !recent(h)).collect();
    hooks.sort_by(|a, b| b["proof"].as_f64().unwrap_or(0.0).partial_cmp(&a["proof"].as_f64().unwrap_or(0.0)).unwrap_or(std::cmp::Ordering::Equal));
    let hook_of = |i: usize| hooks.get(i).map(|h| json!({"hook": h["template"], "type": h["type"], "proof": h["proof"], "example": h["example"]}));
    let mut cands: Vec<Value> = Vec::new();
    for c in inputs["content_map"].as_array().into_iter().flatten().filter(|c| c["status"] == "remix") {
        let topic = c["topic"].as_str().map(str::to_string).unwrap_or_else(|| format!("remix of {}", c["proof"].as_str().unwrap_or("a hit")));
        if c["kind"].as_str().is_some_and(|k| k != kind) || is_made(&topic) { continue; }
        let hook = c["hooks"].as_array().and_then(|h| h.first()).cloned().or_else(|| hook_of(0));
        cands.push(json!({"topic": topic, "kind": kind, "hook": hook, "why": format!("a queued remix: {}", c["proof"].as_str().unwrap_or("a past hit")),
                          "source": "content-map remix", "spec": c}));
    }
    let mut outs: Vec<&Value> = inputs["outliers"].as_array().into_iter().flatten().filter(|o| o["kind"].as_str().is_none_or(|k| k == kind)).collect();
    if let Some(l) = &lane_due {
        outs.sort_by_key(|o| if o["lane"].as_str() == Some(l.as_str()) { 0 } else { 1 });
    }
    for (i, o) in outs.iter().enumerate() {
        let t = o["title"].as_str().unwrap_or("");
        if t.is_empty() || is_made(t) { continue; }
        cands.push(json!({"topic": t, "kind": kind, "lane": o["lane"], "hook": hook_of(i % hooks.len().max(1)),
            "why": format!("{}x its channel's median ({} views on {})", o["multiple"], o["views"], o["channel"].as_str().unwrap_or("?")),
            "source": "outliers", "url": o["url"]}));
        if cands.len() >= 6 { break; }
    }
    let lessons: Vec<Value> = inputs["lessons"].as_array().into_iter().flatten().rev().take(5).map(|l| l["lesson"].clone()).collect();
    json!({"day": day, "slot": slot, "care_day": care, "lane_due": lane_due,
           "pick": if care { Value::Null } else { cands.first().cloned().unwrap_or(Value::Null) },
           "alternative": if care { Value::Null } else { cands.get(1).cloned().unwrap_or(Value::Null) },
           "lessons": lessons, "made_count": made.len(),
           "note": if care { "The rhythm keeps this day for channel care: no new piece." } else if cands.is_empty() {
               "No unmade candidate: run outlier_research, or queue remixes with the results loop." } else { "A proposal only: nothing was changed." }})
}

// ------------------------------------------------------------------------------------------------ fact-check

/// The words that make a line a health or medical claim (the rule: none at all).
pub fn health_flags(text: &str) -> Vec<String> {
    static R: OnceLock<Regex> = OnceLock::new();
    let r = R.get_or_init(|| Regex::new(r"(?i)\b(heal(s|ing)?|cure[sd]?|treat(s|ment|ing)?|therap(y|eutic)|medic(al|ine|inal)|disease|disorder|symptoms?|anxiety|depression|insomnia|sleep(less)? (problems|disorder|aid)|stress relief|relieves? stress|lowers? (stress|blood pressure|cortisol)|blood pressure|cortisol|immun(e|ity)|nervous system|detox|dna|pain relief|relieves? pain|clinically|scientifically proven|proven to|doctors? (say|recommend)|boosts? (your )?(brain|focus|memory)|repairs?)\b").unwrap());
    r.find_iter(text).map(|m| m.as_str().to_string()).collect()
}

/// The lines of a script: a JSON object with `lines` (each a string or an object whose spoken text is `hear`, else
/// `text`, `lyric`, `caption` or `voice`) and `about`, or plain text split into sentences.
pub fn script_lines(script: &Value) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(about) = script["about"].as_str() { out.push(about.to_string()); }
    if let Some(lines) = script["lines"].as_array() {
        for l in lines {
            let t = l.as_str().or_else(|| ["hear", "text", "lyric", "caption", "voice"].iter().find_map(|k| l[*k].as_str()));
            if let Some(t) = t.filter(|t| !t.trim().is_empty()) { out.push(t.trim().to_string()); }
        }
    } else if let Some(t) = script.as_str() {
        out.extend(t.split_inclusive(['.', '!', '?', '\n']).map(str::trim).filter(|s| s.len() > 3).map(str::to_string));
    }
    out
}

/// Is a line a factual claim worth checking? Numbers, dates, named research, superlatives, history.
pub fn is_claim(line: &str) -> bool {
    static R: OnceLock<Regex> = OnceLock::new();
    let r = R.get_or_init(|| Regex::new(r"(?i)(\d|\b(research|study|studies|scientists?|according to|invented|discovered|founded|first|oldest|largest|only|every|always|never|proves?|shows?|means|wrote|composed|built|born|century|percent|hz|hertz|million|billion)\b)").unwrap());
    line.split_whitespace().count() >= 4 && r.is_match(line)
}

/// The worksheet: each claim with its id, line and health flags; a health flag is a major flag at once.
pub fn claims(script: &Value) -> Vec<Value> {
    script_lines(script).into_iter().enumerate().filter(|(_, l)| is_claim(l) || !health_flags(l).is_empty()).map(|(i, l)| {
        let h = health_flags(&l);
        json!({"id": format!("c{}", i + 1), "line": i + 1, "claim": l, "health_flags": h, "major": !h.is_empty(),
               "verdict": if h.is_empty() { Value::Null } else { json!("wrong: breaks the no-health-claims rule") }})
    }).collect()
}

// ------------------------------------------------------------------------------------------------ comments

/// A stable id for a comment without one (its author and text).
pub fn comment_key(author: &str, text: &str) -> String {
    let mut h: u64 = 1469598103934665603;
    for b in author.bytes().chain([0u8]).chain(text.bytes()) { h ^= b as u64; h = h.wrapping_mul(1099511628211); }
    format!("c{h:016x}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_durations_and_links_parse() {
        assert_eq!(parse_count("1.2M views"), Some(1_200_000));
        assert_eq!(parse_count("12K views"), Some(12_000));
        assert_eq!(parse_count("3,456 views"), Some(3456));
        assert_eq!(parse_count("No views"), Some(0));
        assert_eq!(parse_count("views"), None);
        assert_eq!(parse_duration("1:02:03"), Some(3723));
        assert_eq!(parse_duration("0:45"), Some(45));
        assert_eq!(video_ref("/shorts/abc_D-1?feature=x"), Some(("abc_D-1".into(), "short")));
        assert_eq!(video_ref("/watch?v=XYZ123&t=4"), Some(("XYZ123".into(), "long")));
        assert_eq!(video_ref("/channel/x"), None);
    }

    fn v(id: &str, kind: &'static str, ch: &str, views: u64) -> Video {
        Video { id: id.into(), kind, title: format!("t {id}"), channel: ch.into(), channel_url: String::new(), views, seconds: None, lane: "calm".into() }
    }

    #[test]
    fn outliers_compare_with_the_channels_median_of_the_same_kind() {
        let cands = vec![v("a", "short", "A", 9000), v("b", "short", "B", 500), v("c", "long", "A", 4000), v("d", "short", "C", 99999)];
        let mut ch = HashMap::new();
        ch.insert("A".to_string(), vec![v("a1", "short", "A", 1000), v("a2", "short", "A", 2000), v("a3", "short", "A", 3000),
                                        v("l1", "long", "A", 100), v("l2", "long", "A", 100)]);
        ch.insert("B".to_string(), vec![v("b1", "short", "B", 1000), v("b2", "short", "B", 1000), v("b3", "short", "B", 1000)]);
        ch.insert("C".to_string(), vec![v("c1", "short", "C", 1)]);
        let o = outliers(&cands, &ch, 3.0);
        assert_eq!(o.len(), 1, "only a: B is below 3x, A's long has two peers, C has one: {o:?}");
        assert_eq!(o[0]["id"], "a");
        assert_eq!(o[0]["multiple"], 4.5);
        for k in ["title", "channel", "views", "multiple", "seconds", "id"] { assert!(o[0].get(k).is_some(), "hook bank field {k}"); }
    }

    #[test]
    fn rows_from_the_browser_become_videos() {
        let rows = vec![json!({"href": "/watch?v=AAA", "title": " Lofi ", "meta": "1.5M views \u{2022} 2 weeks ago", "channel": "Ch", "duration": "1:00:00"}),
                        json!({"href": "/shorts/BBB", "title": "S", "views": "20K views"}),
                        json!({"href": "/watch?v=CCC", "title": "no views text", "meta": "Streamed"})];
        let vs = videos_from_rows(&rows, "lofi", None);
        assert_eq!(vs.len(), 2);
        assert_eq!((vs[0].views, vs[0].seconds, vs[0].kind), (1_500_000, Some(3600), "long"));
        assert_eq!((vs[1].views, vs[1].kind), (20_000, "short"));
    }

    #[test]
    fn the_proposal_follows_the_rhythm_and_never_repeats_a_made_topic() {
        let today = 1_796_428_800; // 2026-12-05, a Saturday
        assert_eq!(weekday(today), "Sat");
        let inputs = json!({
            "today": today,
            "rhythm": [{"day": "Mon", "piece": "1 long mix"}, {"day": "Tue, Thu, Sat", "piece": "1 infotainment Short"}, {"day": "Sun", "piece": "channel care: replies, numbers"}],
            "lanes": [{"name": "lofi coding"}, {"name": "calm"}],
            "posted": [{"title": "Box breathing 4-4-4-4 for calm focus"}],
            "content_map": [{"status": "remix", "kind": "short", "proof": "box did 4x", "topic": "Box breathing 4-4-4-4 calm focus"},
                            {"status": "remix", "kind": "short", "proof": "478 did 5x", "topic": "4-7-8 breathing in one minute",
                             "hooks": [{"hook": "One minute, one breath", "type": "time-box"}]}],
            "lessons": [{"lesson": "Shorts over 50 s do worse"}],
            "outliers": [{"title": "Rain sounds for coding", "kind": "short", "lane": "lofi coding", "multiple": 6.0, "views": 60000, "channel": "X"}],
            "hook_bank": [{"template": "Save this for later", "type": "save-for-later", "proof": 37, "safe": true, "used": []},
                          {"template": "Unsafe", "type": "plain", "proof": 999, "safe": false, "used": []}]});
        let p = propose(&inputs, "Sat");
        assert_eq!(p["pick"]["topic"], "4-7-8 breathing in one minute", "the made box-breathing remix is skipped: {p}");
        assert_eq!(p["pick"]["hook"]["hook"], "One minute, one breath");
        assert_eq!(p["alternative"]["topic"], "Rain sounds for coding");
        assert_eq!(p["alternative"]["hook"]["hook"], "Save this for later", "unsafe hooks are never offered");
        assert_eq!(p["lessons"][0], "Shorts over 50 s do worse");
        let sun = propose(&inputs, "Sun");
        assert_eq!(sun["care_day"], true);
        assert!(sun["pick"].is_null());
    }

    #[test]
    fn claims_and_health_flags() {
        let script = json!({"lines": [{"hear": "Hello and welcome back."}, {"hear": "432 Hz tuning was popular in the 19th century."},
                                       {"hear": "This frequency heals your nervous system and cures insomnia."},
                                       {"caption": "Tuned to 432 Hz, for relaxation and focus."}, "Just listen."]});
        let c = claims(&script);
        assert_eq!(c.len(), 3, "{c:?}");
        assert_eq!(c[0]["major"], false);
        assert_eq!(c[1]["major"], true);
        assert!(c[1]["health_flags"].as_array().unwrap().len() >= 2);
        assert!(health_flags("Tuned to 432 Hz, for relaxation and focus.").is_empty(), "the allowed wording is not flagged");
        let t = claims(&json!("Mozart wrote it in 1788. It lowers blood pressure."));
        assert_eq!(t.len(), 2);
        assert_eq!(comment_key("a", "b"), comment_key("a", "b"));
        assert_ne!(comment_key("a", "b"), comment_key("ab", ""));
    }
}
