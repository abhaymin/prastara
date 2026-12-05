//! The writing-tells lint: scores a text and lists the signs of AI-generated writing it shows, numbered as the
//! humanizer skill numbers its patterns (skills/humanizer/SKILL.md, after github.com/blader/humanizer, MIT). The
//! detection is Prastara's own: phrase lists and a few regular expressions, so it is fast, deterministic and explains
//! every hit. It cannot judge meaning; the skill's text covers what a lint cannot see.

use regex::Regex;
use serde_json::{json, Value};
use std::sync::OnceLock;

/// One kind of tell.
struct Pattern {
    /// the humanizer's number for it
    num: u32,
    id: &'static str,
    name: &'static str,
    /// how much one hit costs (strong tells cost more)
    weight: f64,
    /// "weak alone": reported, but it costs only when other tells are present too
    weak: bool,
    how: How,
}

enum How {
    /// lower-case phrases matched on word boundaries
    Phrases(&'static [&'static str]),
    /// case-insensitive regular expressions
    Regex(&'static [&'static str]),
    /// a measure computed over the whole text
    Special(fn(&str) -> Vec<(usize, usize)>),
}

const PATTERNS: &[Pattern] = &[
    Pattern { num: 1, id: "not-x-but-y", name: "Not X but Y", weight: 6.0, weak: false, how: How::Regex(&[
        r"\bnot (?:just|only|merely|simply) [^.!?\n]{1,80}?,? but(?: also)?\b",
        r"\b(?:it|this|that)(?:'s| is) not (?:about )?[^.!?\n]{1,60}?[,;:—-]+ (?:it|this|that)(?:'s| is)\b",
        r"\bthis (?:does not|doesn't) mean [^.!?\n]{1,80}[.!] (?:it|this) means\b",
        r"[,;] no (?:guessing|fluff|surprises|drama|hassle|nonsense)\b",
    ]) },
    Pattern { num: 2, id: "one-line-closer", name: "One-line closers and dramatic fragments", weight: 5.0, weak: false, how: How::Phrases(&[
        "that is the real win", "that's the real win", "that distinction matters", "read that again", "let that sink in",
        "the message was clear", "this shows the importance of", "and that changes everything", "that's the point",
        "that is the point", "and that matters", "it was a lesson in",
    ]) },
    Pattern { num: 3, id: "deep-sayings", name: "Sayings that sound deep", weight: 4.0, weak: false, how: How::Phrases(&[
        "the real question is", "at its core", "what really matters", "the deeper issue", "the heart of the matter",
        "is not a tool but a mirror", "the currency of", "the architecture of", "in reality,",
    ]) },
    Pattern { num: 4, id: "staged-run-up", name: "Staged run-up before the point", weight: 4.0, weak: false, how: How::Phrases(&[
        "let's dive in", "let's dive into", "let's explore", "let's break this down", "let's break it down",
        "here's what you need to know", "now let's look at", "without further ado", "here's the thing", "the thing is,",
        "let's be honest", "real talk", "honestly?", "quick note:", "heads up:", "the hard part is", "the part that matters",
    ]) },
    Pattern { num: 5, id: "arguing-with-no-one", name: "Arguing with no one", weight: 4.0, weak: false, how: How::Phrases(&[
        "this isn't about", "this is not about", "i'm not saying", "to be clear,", "don't get me wrong", "this is not to say",
        "one might be tempted to", "a tempting approach would be", "you might think", "it would be easy to just",
    ]) },
    Pattern { num: 6, id: "forced-triads", name: "Forced triads", weight: 1.5, weak: true, how: How::Special(triads) },
    Pattern { num: 7, id: "repeated-openings", name: "Repeated sentence openings", weight: 2.0, weak: true, how: How::Special(repeated_openings) },
    Pattern { num: 8, id: "dashes", name: "Dashes as the universal connector", weight: 3.0, weak: false, how: How::Special(dashes) },
    Pattern { num: 9, id: "stacked-qualifiers", name: "Stacked qualifiers", weight: 2.0, weak: true, how: How::Phrases(&[
        "could potentially", "might arguably", "it's also possible", "in some cases it may", "may potentially", "could possibly",
    ]) },
    Pattern { num: 12, id: "ai-words", name: "Overused AI words", weight: 2.0, weak: false, how: How::Phrases(&[
        "delve", "delves", "delving", "tapestry", "testament", "pivotal", "meticulous", "meticulously", "intricate",
        "intricacies", "interplay", "garner", "garnered", "bolstered", "underscore", "underscores", "showcase", "showcases",
        "vibrant", "crucial", "enduring", "deep dive", "landscape", "align with", "aligns with", "realm", "embark",
        "elevate", "seamless", "seamlessly", "robust", "leverage", "navigate the", "ever-evolving", "game-changer",
    ]) },
    Pattern { num: 13, id: "inflated-significance", name: "Inflated significance", weight: 4.0, weak: false, how: How::Phrases(&[
        "stands as a testament", "a pivotal moment", "a crucial moment", "plays a key role", "plays a crucial role",
        "plays a pivotal role", "underscores its importance", "reflects a broader", "enduring legacy", "lasting legacy",
        "setting the stage for", "evolving landscape", "indelible mark", "continues to thrive", "the future looks bright",
        "exciting times ahead", "a step in the right direction",
    ]) },
    Pattern { num: 14, id: "vague-association", name: "Vague connection or association", weight: 1.0, weak: true, how: How::Phrases(&[
        "in association with", "in connection with", "associated with", "is linked to", "are linked to", "tied to",
    ]) },
    Pattern { num: 15, id: "shallow-ing", name: "Shallow -ing phrases", weight: 2.5, weak: false, how: How::Regex(&[
        r", (?:highlighting|underscoring|emphasizing|emphasising|ensuring|reflecting|symbolizing|symbolising|contributing to|cultivating|fostering|encompassing|showcasing)\b",
    ]) },
    Pattern { num: 16, id: "sales-language", name: "Sales language", weight: 2.5, weak: false, how: How::Phrases(&[
        "nestled", "in the heart of", "breathtaking", "must-visit", "stunning", "renowned", "diverse array",
        "rich tapestry", "commitment to", "natural beauty", "groundbreaking", "exemplifies", "profound",
    ]) },
    Pattern { num: 17, id: "borrowed-authority", name: "Borrowed authority", weight: 3.0, weak: false, how: How::Phrases(&[
        "experts argue", "experts say", "observers have cited", "industry reports", "some critics", "several publications",
        "independent coverage", "active social media presence",
    ]) },
    Pattern { num: 18, id: "copula-avoidance", name: "Avoiding is, are and has", weight: 1.5, weak: true, how: How::Phrases(&[
        "serves as", "stands as", "functions as", "operates as", "boasts a", "boasts an",
    ]) },
    Pattern { num: 19, id: "bold-decoration", name: "Bold as decoration", weight: 1.5, weak: true, how: How::Special(bold_labels) },
    Pattern { num: 21, id: "curly-quotes", name: "Curly quotation marks", weight: 0.5, weak: true, how: How::Regex(&["[\u{201C}\u{201D}]"]) },
    Pattern { num: 22, id: "chatbot-residue", name: "Chatbot residue", weight: 8.0, weak: false, how: How::Phrases(&[
        "i hope this helps", "of course!", "certainly!", "great question", "you're absolutely right", "would you like me to",
        "want me to", "should i continue", "let me know if", "feel free to", "happy to help", "as an ai",
    ]) },
    Pattern { num: 23, id: "knowledge-limits", name: "Knowledge-limit disclaimers and guesses", weight: 5.0, weak: false, how: How::Phrases(&[
        "as of my last", "up to my last training", "my knowledge cutoff", "while specific details are limited",
        "based on available information", "not publicly available", "not widely documented", "maintains a low profile",
        "it is believed that",
    ]) },
    Pattern { num: 25, id: "about-the-document", name: "Writing about the document instead of its subject", weight: 2.0, weak: true, how: How::Phrases(&[
        "the table below", "this section is organized", "this article will", "in this article", "in this post, we",
        "in conclusion", "to sum up",
    ]) },
];

fn words(text: &str) -> usize {
    text.split_whitespace().filter(|w| w.chars().any(char::is_alphanumeric)).count()
}

fn re_cache() -> &'static Vec<(u32, Vec<Regex>)> {
    static R: OnceLock<Vec<(u32, Vec<Regex>)>> = OnceLock::new();
    R.get_or_init(|| PATTERNS.iter().filter_map(|p| match p.how {
        How::Regex(list) => Some((p.num, list.iter().map(|r| Regex::new(&format!("(?i){r}")).expect("lint regex")).collect())),
        _ => None,
    }).collect())
}

fn phrase_hits(lower: &str, phrases: &[&str]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for ph in phrases {
        let mut from = 0;
        while let Some(i) = lower[from..].find(ph) {
            let at = from + i;
            let end = at + ph.len();
            let wordy = |c: char| c.is_alphanumeric() || c == '_';
            let ok_before = !ph.starts_with(|c: char| c.is_alphanumeric()) || lower[..at].chars().next_back().is_none_or(|c| !wordy(c));
            let ok_after = !ph.ends_with(|c: char| c.is_alphanumeric()) || lower[end..].chars().next().is_none_or(|c| !wordy(c));
            if ok_before && ok_after {
                out.push((at, end));
            }
            from = end;
        }
    }
    out.sort();
    out
}

/// Sentences with their byte ranges (split on . ! ? and line breaks).
fn sentences(text: &str) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, c) in text.char_indices() {
        if matches!(c, '.' | '!' | '?' | '\n') {
            let end = i + c.len_utf8();
            if text[start..end].trim().len() > 1 {
                out.push((start, end));
            }
            start = end;
        }
    }
    if text[start..].trim().len() > 1 {
        out.push((start, text.len()));
    }
    out
}

/// "X, Y, and Z" lists: a tell only when they are dense (one per 60 words or more, at least three).
fn triads(text: &str) -> Vec<(usize, usize)> {
    static R: OnceLock<Regex> = OnceLock::new();
    let r = R.get_or_init(|| Regex::new(r"\b[\w-]+(?: [\w-]+)?, [\w-]+(?: [\w-]+)?,? (?:and|or) [\w-]+\b").unwrap());
    let hits: Vec<(usize, usize)> = r.find_iter(text).map(|m| (m.start(), m.end())).collect();
    if hits.len() >= 3 && hits.len() * 60 >= words(text) { hits } else { vec![] }
}

/// Three or more sentences in a row that start with the same word.
fn repeated_openings(text: &str) -> Vec<(usize, usize)> {
    let s = sentences(text);
    let first = |r: &(usize, usize)| text[r.0..r.1].split_whitespace().next().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase()).unwrap_or_default();
    let mut out = Vec::new();
    let mut i = 0;
    while i < s.len() {
        let w = first(&s[i]);
        let mut j = i + 1;
        while j < s.len() && !w.is_empty() && first(&s[j]) == w {
            j += 1;
        }
        if j - i >= 3 {
            out.extend(s[i..j].iter().map(|r| (r.0 + (text[r.0..r.1].len() - text[r.0..r.1].trim_start().len()), r.0 + text[r.0..r.1].trim_end().len())));
        }
        i = j;
    }
    out
}

/// Em dashes (and spaced double hyphens) at more than one per 120 words, or three in one paragraph.
fn dashes(text: &str) -> Vec<(usize, usize)> {
    let hits: Vec<(usize, usize)> = text.match_indices('\u{2014}').map(|(i, s)| (i, i + s.len()))
        .chain(text.match_indices(" -- ").map(|(i, s)| (i, i + s.len()))).collect();
    let dense = hits.len() >= 2 && hits.len() * 120 > words(text);
    let crowded = text.split("\n\n").any(|p| p.matches('\u{2014}').count() >= 3);
    if dense || crowded { hits } else { vec![] }
}

/// Bold labels at the start of list items or lines ("- **Speed:** ..."), three or more.
fn bold_labels(text: &str) -> Vec<(usize, usize)> {
    static R: OnceLock<Regex> = OnceLock::new();
    let r = R.get_or_init(|| Regex::new(r"(?m)^\s*(?:[-*+]|\d+\.)?\s*\*\*[^*\n]{1,40}\*\*:?").unwrap());
    let hits: Vec<(usize, usize)> = r.find_iter(text).map(|m| (m.start(), m.end())).collect();
    if hits.len() >= 3 { hits } else { vec![] }
}

fn snippet(text: &str, a: usize, b: usize) -> String {
    let mut s = a.saturating_sub(30);
    while !text.is_char_boundary(s) { s -= 1; }
    let mut e = (b + 30).min(text.len());
    while !text.is_char_boundary(e) { e += 1; }
    let mut out = text[s..e].replace('\n', " ");
    if s > 0 { out.insert(0, '\u{2026}'); }
    if e < text.len() { out.push('\u{2026}'); }
    out
}

/// Lint `text`: {score (100 = no tells), words, verdict, tells: [{pattern, id, name, count, weak, examples: [{at, text}]}]}.
pub fn lint(text: &str) -> Value {
    let lower = text.to_lowercase();
    // lower-casing can change byte lengths for a few scripts: then phrase positions are taken on the original
    let same_len = lower.len() == text.len();
    let base = if same_len { lower.as_str() } else { text };
    let mut tells = Vec::new();
    let mut strong_cost = 0.0;
    let mut weak_cost = 0.0;
    for p in PATTERNS {
        let hits: Vec<(usize, usize)> = match p.how {
            How::Phrases(list) => phrase_hits(base, list),
            How::Regex(_) => re_cache().iter().find(|(n, _)| *n == p.num).map(|(_, rs)| {
                let mut v: Vec<(usize, usize)> = rs.iter().flat_map(|r| r.find_iter(text).map(|m| (m.start(), m.end()))).collect();
                v.sort();
                v
            }).unwrap_or_default(),
            How::Special(f) => f(text),
        };
        if hits.is_empty() {
            continue;
        }
        // the first hits cost full weight, later ones less: ten "crucial"s are one habit
        let cost: f64 = (0..hits.len()).map(|i| p.weight / (1.0 + i as f64 * 0.5)).sum();
        if p.weak { weak_cost += cost } else { strong_cost += cost }
        tells.push(json!({"pattern": p.num, "id": p.id, "name": p.name, "count": hits.len(), "weak": p.weak,
            "examples": hits.iter().take(5).map(|(a, b)| json!({"at": a, "match": &text[*a..*b], "text": snippet(text, *a, *b)})).collect::<Vec<_>>()}));
    }
    // weak tells count only beside strong ones; the cost is per 300 words so a long text is not punished for length
    let n = words(text).max(1) as f64;
    let scale = (300.0 / n).clamp(0.25, 2.0);
    let cost = (strong_cost + if strong_cost > 0.0 { weak_cost } else { weak_cost * 0.25 }) * scale;
    let score = (100.0 - cost).clamp(0.0, 100.0).round();
    let verdict = match score as i64 {
        90..=100 => "reads like a person wrote it",
        70..=89 => "a few tells: fix the listed ones",
        40..=69 => "many tells: rewrite with the humanizer skill",
        _ => "reads as machine-written: rewrite",
    };
    json!({"score": score, "words": n as u64, "verdict": verdict, "tells": tells})
}

/// The lint as plain text for a model or a terminal.
pub fn report(v: &Value) -> String {
    let mut s = format!("Writing tells: score {}/100 over {} words ({}).\n", v["score"], v["words"], v["verdict"].as_str().unwrap_or(""));
    for t in v["tells"].as_array().into_iter().flatten() {
        s.push_str(&format!("\n\u{00a7}{} {} x{}{}\n", t["pattern"], t["name"].as_str().unwrap_or(""), t["count"],
                            if t["weak"] == true { " (weak alone)" } else { "" }));
        for e in t["examples"].as_array().into_iter().flatten() {
            s.push_str(&format!("  - {}\n", e["text"].as_str().unwrap_or("")));
        }
    }
    if v["tells"].as_array().is_none_or(|a| a.is_empty()) {
        s.push_str("No tells found.\n");
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(v: &Value) -> Vec<String> {
        v["tells"].as_array().unwrap().iter().map(|t| t["id"].as_str().unwrap().to_string()).collect()
    }

    #[test]
    fn plain_writing_scores_high_with_no_tells() {
        let v = lint("We moved the build to a faster machine on Tuesday. Compile time dropped from nine minutes to four. \
                      The tests still take two minutes, so that is the next thing to look at.");
        assert_eq!(v["score"], 100.0, "{v}");
        assert!(ids(&v).is_empty());
    }

    #[test]
    fn a_chatbot_paragraph_is_caught_on_every_strong_tell() {
        let t = "Great question! Let's dive in. This is not just a tool, but a testament to the evolving landscape of \
                 design \u{2014} a pivotal moment \u{2014} showcasing what teams can do \u{2014} truly. It plays a crucial role, \
                 highlighting the interplay of craft and speed. I hope this helps!";
        let v = lint(t);
        let got = ids(&v);
        for want in ["not-x-but-y", "staged-run-up", "ai-words", "inflated-significance", "dashes", "shallow-ing", "chatbot-residue"] {
            assert!(got.iter().any(|g| g == want), "missing {want} in {got:?}");
        }
        assert!(v["score"].as_f64().unwrap() < 40.0, "{v}");
        let r = report(&v);
        assert!(r.contains("\u{00a7}22 Chatbot residue"), "{r}");
    }

    #[test]
    fn phrases_match_whole_words_only() {
        // "underscores" in a file name, "crucially" is not "crucial", "delver" is not "delve"
        let v = lint("Set my_var_underscores_ok. The delver ran. Crucially nothing broke.");
        assert!(!ids(&v).contains(&"ai-words".to_string()), "{v}");
    }

    #[test]
    fn weak_tells_alone_barely_cost() {
        let v = lint("It serves as the main door. The kitchen has a sink.");
        assert!(ids(&v).contains(&"copula-avoidance".to_string()));
        assert!(v["score"].as_f64().unwrap() >= 95.0, "{v}");
    }

    #[test]
    fn repeated_openings_and_bold_labels_need_three() {
        let v = lint("The cat sat. The dog ran. The bird sang. A fish swam.");
        assert!(ids(&v).contains(&"repeated-openings".to_string()));
        let v = lint("- **Speed:** fast\n- **Cost:** low\n- **Risk:** none\n");
        assert!(ids(&v).contains(&"bold-decoration".to_string()));
        let v = lint("- **Speed:** fast\n- **Cost:** low\n");
        assert!(!ids(&v).contains(&"bold-decoration".to_string()));
    }

    #[test]
    fn non_latin_text_does_not_panic() {
        let v = lint("नमस्ते दुनिया। यह एक परीक्षण है — और यह ठीक है। İstanbul ÇOK güzel.");
        assert!(v["score"].is_number());
    }
}
