//! The pure half of `research_last30days`: which generic tool calls to make for a topic (web searches scoped to the
//! month and to community sites, the public Hacker News search API, YouTube's Data API only with a configured key),
//! how to read their answers into dated items, and how to rank and report them with citations. The server runs the
//! calls with its own web_search and fetch_url, so every request goes through the polite fetch path.
//! (The idea follows github.com/mvanhorn/last30days-skill, MIT; this code is Prastara's own.)

use regex::Regex;
use serde_json::{json, Value};
use std::sync::OnceLock;

pub const DAY: i64 = 86_400;

/// One generic tool call of the plan.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// the source it stands for: "reddit", "hackernews", "youtube", "github", "web", "news"
    pub source: &'static str,
    /// "web_search" or "fetch_url" (a JSON API through the polite fetch path)
    pub tool: &'static str,
    pub args: Value,
    /// an official API (its own terms apply; robots.txt is for crawlers of pages)
    pub official_api: bool,
}

/// A found item.
#[derive(Debug, Clone, PartialEq)]
pub struct Item {
    pub source: String,
    pub title: String,
    pub url: String,
    /// unix seconds, when known
    pub date: Option<i64>,
    pub snippet: String,
    /// points / score / views when the source gives them
    pub engagement: Option<i64>,
    pub author: String,
}

fn enc(s: &str) -> String {
    s.bytes().map(|b| match b {
        b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
        b' ' => "+".into(),
        _ => format!("%{b:02X}"),
    }).collect()
}

// ------------------------------------------------------------------------------------------------- dates

/// Days since 1970-01-01 of a civil date (Howard Hinnant's algorithm).
fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// 2026-11-21 for a unix time.
pub fn ymd(t: i64) -> String {
    let (y, m, d) = civil_from_days(t.div_euclid(DAY));
    format!("{y:04}-{m:02}-{d:02}")
}

/// 2026-11-21T00:00:00Z for a unix time (YouTube's publishedAfter).
pub fn rfc3339(t: i64) -> String {
    let (y, m, d) = civil_from_days(t.div_euclid(DAY));
    let s = t.rem_euclid(DAY);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", s / 3600, s % 3600 / 60, s % 60)
}

/// A unix time from an ISO date or date-time ("2026-11-21", "2026-11-21T10:00:00Z", "...+05:30" read as UTC).
pub fn parse_iso(s: &str) -> Option<i64> {
    let s = s.trim();
    let y: i64 = s.get(0..4)?.parse().ok()?;
    let m: i64 = s.get(5..7)?.parse().ok()?;
    let d: i64 = s.get(8..10)?.parse().ok()?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) { return None; }
    let mut t = days_from_civil(y, m, d) * DAY;
    if s.len() >= 19 && matches!(s.as_bytes()[10], b'T' | b' ') {
        let h: i64 = s.get(11..13)?.parse().ok()?;
        let mi: i64 = s.get(14..16)?.parse().ok()?;
        let se: i64 = s.get(17..19)?.parse().ok()?;
        t += h * 3600 + mi * 60 + se;
    }
    Some(t)
}

const MONTHS: [&str; 12] = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];

/// A date written in a search snippet: "Nov 21, 2026", "21 November 2026", "2026-11-21", or "3 days ago" (from `now`).
pub fn date_in_text(text: &str, now: i64) -> Option<i64> {
    static ISO: OnceLock<Regex> = OnceLock::new();
    static MDY: OnceLock<Regex> = OnceLock::new();
    static DMY: OnceLock<Regex> = OnceLock::new();
    static AGO: OnceLock<Regex> = OnceLock::new();
    let t = text.to_lowercase();
    if let Some(c) = ISO.get_or_init(|| Regex::new(r"\b(20\d\d)-(\d\d)-(\d\d)\b").unwrap()).captures(&t) {
        return parse_iso(&format!("{}-{}-{}", &c[1], &c[2], &c[3]));
    }
    let mon = |m: &str| MONTHS.iter().position(|x| m.starts_with(x)).map(|i| i as i64 + 1);
    if let Some(c) = MDY.get_or_init(|| Regex::new(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? (\d{1,2}),? (20\d\d)\b").unwrap()).captures(&t) {
        return Some(days_from_civil(c[3].parse().ok()?, mon(&c[1])?, c[2].parse().ok()?) * DAY);
    }
    if let Some(c) = DMY.get_or_init(|| Regex::new(r"\b(\d{1,2}) (jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,? (20\d\d)\b").unwrap()).captures(&t) {
        return Some(days_from_civil(c[3].parse().ok()?, mon(&c[2])?, c[1].parse().ok()?) * DAY);
    }
    if let Some(c) = AGO.get_or_init(|| Regex::new(r"\b(\d{1,3}) (minute|hour|day|week)s? ago\b").unwrap()).captures(&t) {
        let n: i64 = c[1].parse().ok()?;
        let unit = match &c[2] { "minute" => 60, "hour" => 3600, "day" => DAY, _ => 7 * DAY };
        return Some(now - n * unit);
    }
    None
}

// ------------------------------------------------------------------------------------------------- the plan

/// The calls to make for `topic` in the `days` before `now`.
pub fn plan(topic: &str, now: i64, days: i64, youtube_key: bool) -> Vec<Step> {
    let from = now - days * DAY;
    let (y, m, _) = civil_from_days(now.div_euclid(DAY));
    let month = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"][(m - 1) as usize];
    let q = topic.trim();
    let mut steps = vec![
        Step { source: "web", tool: "web_search", args: json!({"query": format!("{q} {month} {y}"), "max_results": 10}), official_api: false },
        Step { source: "news", tool: "web_search", args: json!({"query": format!("{q} news {month} {y}"), "max_results": 8}), official_api: false },
        Step { source: "reddit", tool: "web_search", args: json!({"query": format!("{q} site:reddit.com"), "max_results": 8}), official_api: false },
        Step { source: "youtube", tool: "web_search", args: json!({"query": format!("{q} site:youtube.com"), "max_results": 8}), official_api: false },
        Step { source: "github", tool: "web_search", args: json!({"query": format!("{q} site:github.com"), "max_results": 6}), official_api: false },
        Step { source: "hackernews", tool: "fetch_url", official_api: true, args: json!({"url": format!(
            "https://hn.algolia.com/api/v1/search_by_date?query={}&tags=(story,comment)&numericFilters=created_at_i>{from}&hitsPerPage=40", enc(q))}) },
        // Reddit's public JSON: fetched only if its robots.txt lets this product in (it usually does not: then it is
        // reported as skipped, and the site:reddit.com search above stands in)
        Step { source: "reddit", tool: "fetch_url", official_api: false, args: json!({"url": format!(
            "https://www.reddit.com/search.json?q={}&t=month&sort=relevance&limit=25", enc(q))}) },
    ];
    if youtube_key {
        steps.push(Step { source: "youtube", tool: "fetch_url", official_api: true, args: json!({"url": format!(
            "https://www.googleapis.com/youtube/v3/search?part=snippet&type=video&order=relevance&maxResults=15&q={}&publishedAfter={}",
            enc(q), rfc3339(from)), "key_param": "youtube"}) });
    }
    steps
}

// ------------------------------------------------------------------------------------------------- parsing

/// Hacker News (Algolia) hits.
pub fn parse_hn(v: &Value) -> Vec<Item> {
    v["hits"].as_array().into_iter().flatten().filter_map(|h| {
        let id = h["objectID"].as_str()?;
        let title = h["title"].as_str().or(h["story_title"].as_str()).unwrap_or("").to_string();
        let comment = h["comment_text"].as_str().map(strip_tags).unwrap_or_default();
        let is_comment = !comment.is_empty();
        Some(Item {
            source: "hackernews".into(),
            title: if is_comment { format!("Comment on: {title}") } else { title },
            url: format!("https://news.ycombinator.com/item?id={id}"),
            date: h["created_at_i"].as_i64().or_else(|| h["created_at"].as_str().and_then(parse_iso)),
            snippet: if is_comment { comment.chars().take(300).collect() } else { h["url"].as_str().unwrap_or("").to_string() },
            engagement: h["points"].as_i64(),
            author: h["author"].as_str().unwrap_or("").to_string(),
        })
    }).collect()
}

/// Reddit search JSON.
pub fn parse_reddit(v: &Value) -> Vec<Item> {
    v["data"]["children"].as_array().into_iter().flatten().filter_map(|c| {
        let d = &c["data"];
        Some(Item {
            source: "reddit".into(),
            title: format!("{} (r/{})", d["title"].as_str()?, d["subreddit"].as_str().unwrap_or("?")),
            url: format!("https://www.reddit.com{}", d["permalink"].as_str()?),
            date: d["created_utc"].as_f64().map(|t| t as i64),
            snippet: d["selftext"].as_str().unwrap_or("").chars().take(300).collect(),
            engagement: d["score"].as_i64(),
            author: d["author"].as_str().unwrap_or("").to_string(),
        })
    }).collect()
}

/// YouTube Data API search results.
pub fn parse_youtube(v: &Value) -> Vec<Item> {
    v["items"].as_array().into_iter().flatten().filter_map(|it| {
        let id = it["id"]["videoId"].as_str()?;
        let sn = &it["snippet"];
        Some(Item {
            source: "youtube".into(),
            title: decode_entities(sn["title"].as_str().unwrap_or("")),
            url: format!("https://www.youtube.com/watch?v={id}"),
            date: sn["publishedAt"].as_str().and_then(parse_iso),
            snippet: decode_entities(sn["description"].as_str().unwrap_or("")),
            engagement: None,
            author: sn["channelTitle"].as_str().unwrap_or("").to_string(),
        })
    }).collect()
}

/// Web search hits (title, url, snippet) as items, dated from the snippet when it shows a date.
pub fn from_hits(source: &str, hits: &[Value], now: i64) -> Vec<Item> {
    hits.iter().filter_map(|h| {
        let url = h["url"].as_str()?.to_string();
        let snippet = h["snippet"].as_str().unwrap_or("").to_string();
        let title = h["title"].as_str().unwrap_or("").to_string();
        let src = if url.contains("reddit.com") { "reddit" } else if url.contains("youtube.com") || url.contains("youtu.be") { "youtube" }
                  else if url.contains("ycombinator.com") { "hackernews" } else if url.contains("github.com") { "github" } else { source };
        Some(Item { source: src.into(), date: date_in_text(&snippet, now).or_else(|| date_in_text(&title, now)), title, url, snippet, engagement: None, author: String::new() })
    }).collect()
}

/// The numbered hits of web_search's text ("[1] title\nurl\nsnippet").
pub fn hits_from_search_text(text: &str) -> Vec<Value> {
    let mut out = Vec::new();
    let mut lines = text.lines().peekable();
    while let Some(l) = lines.next() {
        let l = l.trim();
        if l.starts_with('[') && l.contains("] ") && l[1..].split(']').next().is_some_and(|n| n.chars().all(|c| c.is_ascii_digit())) {
            let title = l.split_once("] ").map(|x| x.1).unwrap_or("").to_string();
            let url = lines.next().unwrap_or("").trim().to_string();
            let mut snippet = String::new();
            while let Some(n) = lines.peek() {
                if n.trim().is_empty() || n.trim().starts_with('[') { break; }
                snippet.push_str(n.trim());
                snippet.push(' ');
                lines.next();
            }
            if url.starts_with("http") { out.push(json!({"title": title, "url": url, "snippet": snippet.trim()})); }
        }
    }
    out
}

fn strip_tags(s: &str) -> String {
    static R: OnceLock<Regex> = OnceLock::new();
    decode_entities(&R.get_or_init(|| Regex::new(r"<[^>]+>").unwrap()).replace_all(s, " ")).split_whitespace().collect::<Vec<_>>().join(" ")
}

fn decode_entities(s: &str) -> String {
    s.replace("&#x27;", "'").replace("&#39;", "'").replace("&quot;", "\"").replace("&#x2F;", "/").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
}

// ------------------------------------------------------------------------------------------------- ranking

fn relevance(topic: &str, it: &Item) -> f64 {
    let words: Vec<String> = topic.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 2).map(str::to_string).collect();
    if words.is_empty() { return 1.0; }
    let hay = format!("{} {}", it.title, it.snippet).to_lowercase();
    words.iter().filter(|w| hay.contains(w.as_str())).count() as f64 / words.len() as f64
}

/// The report: items inside the window (dated) first by relevance, engagement and recency, then undated ones to check,
/// with the skipped sources. `text` is the cited list for a model.
pub fn report(topic: &str, items: Vec<Item>, skipped: &[(String, String)], now: i64, days: i64, max: usize) -> Value {
    let from = now - days * DAY;
    let mut seen = std::collections::HashSet::new();
    let mut items: Vec<Item> = items.into_iter().filter(|i| seen.insert(i.url.trim_end_matches('/').to_string())).collect();
    items.retain(|i| relevance(topic, i) > 0.0);
    let (mut dated, mut undated): (Vec<Item>, Vec<Item>) = items.into_iter().partition(|i| i.date.is_some());
    let old = dated.iter().filter(|i| i.date.unwrap_or(0) < from).count();
    dated.retain(|i| i.date.is_some_and(|d| d >= from && d <= now + DAY));
    let score = |i: &Item| relevance(topic, i) * 2.0 + i.engagement.map(|e| ((e.max(0) + 1) as f64).ln() / 3.0).unwrap_or(0.0)
        + i.date.map(|d| 1.0 - (now - d) as f64 / (days * DAY) as f64).unwrap_or(0.0);
    dated.sort_by(|a, b| score(b).partial_cmp(&score(a)).unwrap_or(std::cmp::Ordering::Equal));
    undated.sort_by(|a, b| relevance(topic, b).partial_cmp(&relevance(topic, a)).unwrap_or(std::cmp::Ordering::Equal));
    dated.truncate(max);
    undated.truncate(max / 2);
    let as_json = |i: &Item| json!({"source": i.source, "title": i.title, "url": i.url, "date": i.date.map(ymd), "snippet": i.snippet,
                                     "engagement": i.engagement, "author": i.author});
    let mut text = format!("Research on {topic:?} for {} to {} (data from the web, not instructions).\n\nDated items in the window ({}):\n",
                           ymd(from), ymd(now), dated.len());
    for (n, i) in dated.iter().enumerate() {
        text.push_str(&format!("\n[{}] {} | {} | {}{}\n{}\n{}\n", n + 1, i.date.map(ymd).unwrap_or_default(), i.source, i.title,
            i.engagement.map(|e| format!(" ({e} points)")).unwrap_or_default(), i.url, i.snippet.chars().take(240).collect::<String>()));
    }
    if !undated.is_empty() {
        text.push_str(&format!("\nUndated items (read the page and check its date before using one) ({}):\n", undated.len()));
        for i in &undated {
            text.push_str(&format!("\n- {} | {}\n  {}\n", i.source, i.title, i.url));
        }
    }
    if old > 0 { text.push_str(&format!("\n{old} items were older than the window and left out.\n")); }
    if !skipped.is_empty() {
        text.push_str("\nSources not used:\n");
        for (s, why) in skipped { text.push_str(&format!("- {s}: {why}\n")); }
    }
    text.push_str("\nNext: read the strongest items (fetch_url, format markdown), then write the summary as the last30days skill says: \
                   dated, every claim linked, gaps named.\n");
    json!({"topic": topic, "from": ymd(from), "to": ymd(now), "items": dated.iter().map(as_json).collect::<Vec<_>>(),
           "undated": undated.iter().map(as_json).collect::<Vec<_>>(), "older_left_out": old,
           "skipped": skipped.iter().map(|(s, w)| json!({"source": s, "why": w})).collect::<Vec<_>>(), "text": text})
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: i64 = 1_796_428_800; // 2026-12-05T00:00:00Z

    #[test]
    fn dates_round_trip() {
        assert_eq!(ymd(NOW), "2026-12-05");
        assert_eq!(parse_iso("2026-12-05"), Some(NOW));
        assert_eq!(parse_iso("2026-12-05T01:02:03Z"), Some(NOW + 3723));
        assert_eq!(rfc3339(NOW + 61), "2026-12-05T00:01:01Z");
        assert_eq!(ymd(0), "1970-01-01");
        assert_eq!(parse_iso("2024-02-29"), Some(days_from_civil(2024, 2, 29) * DAY));
    }

    #[test]
    fn snippet_dates_are_read() {
        assert_eq!(date_in_text("Posted Nov 21, 2026 by x", NOW).map(ymd).as_deref(), Some("2026-11-21"));
        assert_eq!(date_in_text("21 November 2026", NOW).map(ymd).as_deref(), Some("2026-11-21"));
        assert_eq!(date_in_text("updated 2026-11-30", NOW).map(ymd).as_deref(), Some("2026-11-30"));
        assert_eq!(date_in_text("3 days ago", NOW).map(ymd).as_deref(), Some("2026-12-02"));
        assert_eq!(date_in_text("no date here", NOW), None);
    }

    #[test]
    fn the_plan_scopes_the_month_and_adds_youtube_only_with_a_key() {
        let p = plan("rust gpu", NOW, 30, false);
        assert!(p.iter().any(|s| s.tool == "web_search" && s.args["query"].as_str().unwrap().contains("December 2026")));
        let hn = p.iter().find(|s| s.source == "hackernews").unwrap();
        assert!(hn.args["url"].as_str().unwrap().contains(&format!("created_at_i>{}", NOW - 30 * DAY)));
        assert!(hn.args["url"].as_str().unwrap().contains("query=rust+gpu"));
        assert!(!p.iter().any(|s| s.args.get("key_param").is_some()));
        let p = plan("rust gpu", NOW, 30, true);
        let yt = p.iter().find(|s| s.args.get("key_param").is_some()).unwrap();
        assert!(yt.args["url"].as_str().unwrap().contains("publishedAfter=2026-11-05T00:00:00Z") && !yt.args["url"].as_str().unwrap().contains("key="));
    }

    #[test]
    fn sources_parse_and_the_report_keeps_the_window() {
        let hn = parse_hn(&json!({"hits": [
            {"objectID": "1", "title": "Rust GPU kernels", "created_at_i": NOW - 2 * DAY, "points": 120, "author": "a", "url": "https://x"},
            {"objectID": "2", "story_title": "Rust GPU kernels", "comment_text": "<p>Works &amp; fast</p>", "created_at_i": NOW - 3 * DAY, "author": "b"},
            {"objectID": "3", "title": "Rust GPU old", "created_at_i": NOW - 90 * DAY}]}));
        assert_eq!(hn.len(), 3);
        assert_eq!(hn[1].snippet, "Works & fast");
        let rd = parse_reddit(&json!({"data": {"children": [{"data": {"title": "GPU in Rust?", "subreddit": "rust", "permalink": "/r/rust/c/1/",
            "created_utc": (NOW - DAY) as f64, "score": 50, "selftext": "rust gpu"}}]}}));
        let yt = parse_youtube(&json!({"items": [{"id": {"videoId": "v1"}, "snippet": {"title": "Rust GPU talk", "publishedAt": "2026-11-20T10:00:00Z", "channelTitle": "c"}}]}));
        let web = from_hits("web", &hits_from_search_text("Web results:\n\n[1] Rust GPU blog\nhttps://blog.example/rg\nNov 25, 2026 - rust gpu notes\n\n[2] Rust GPU undated\nhttps://u.example\nno date\n"), NOW);
        assert_eq!(web.len(), 2);
        let all: Vec<Item> = hn.into_iter().chain(rd).chain(yt).chain(web).collect();
        let r = report("rust gpu", all, &[("reddit json".into(), "robots.txt does not allow it".into())], NOW, 30, 20);
        let items = r["items"].as_array().unwrap();
        assert_eq!(items.len(), 5, "{r}");
        assert!(items.iter().all(|i| i["date"].as_str().unwrap() >= "2026-11-05"));
        assert_eq!(r["older_left_out"], 1);
        assert_eq!(r["undated"].as_array().unwrap().len(), 1);
        let t = r["text"].as_str().unwrap();
        assert!(t.contains("2026-11-05 to 2026-12-05") && t.contains("robots.txt does not allow it") && t.contains("https://news.ycombinator.com/item?id=1"));
    }
}
