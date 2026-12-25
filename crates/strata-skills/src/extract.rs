//! HTML extraction for the shared fetch path: CSS-selector extraction, Markdown output, visible text and links, and
//! adaptive re-finding of an element whose selector stopped matching after a site changed (the idea of Scrapling's
//! adaptive scraping, github.com/D4Vinci/Scrapling, BSD-3-Clause; this code is Prastara's own).

use ego_tree::NodeRef;
use scraper::{ElementRef, Html, Node, Selector};
use serde_json::{json, Value};

const SKIP: &[&str] = &["script", "style", "noscript", "template", "svg", "canvas", "iframe", "head", "object"];
const BLOCK: &[&str] = &["p", "div", "section", "article", "main", "header", "footer", "aside", "nav", "form", "figure",
    "figcaption", "table", "tr", "ul", "ol", "dl", "dt", "dd", "blockquote", "pre", "h1", "h2", "h3", "h4", "h5", "h6", "li", "details", "summary"];

/// The page's visible text: block elements on their own lines, scripts and styles left out.
pub fn visible_text(doc: &Html) -> String {
    let mut out = String::new();
    fn walk(n: NodeRef<Node>, out: &mut String) {
        match n.value() {
            Node::Text(t) => out.push_str(t),
            Node::Element(e) => {
                let name = e.name();
                if SKIP.contains(&name) { return; }
                let block = BLOCK.contains(&name) || name == "br";
                if block && !out.ends_with('\n') { out.push('\n'); }
                for c in n.children() { walk(c, out); }
                if block && !out.ends_with('\n') { out.push('\n'); }
            }
            _ => for c in n.children() { walk(c, out); },
        }
    }
    walk(doc.tree.root(), &mut out);
    tidy(&out)
}

/// Collapse runs of spaces inside lines and of blank lines.
fn tidy(s: &str) -> String {
    let mut out = String::new();
    let mut blank = 0;
    for line in s.lines() {
        let l = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if l.is_empty() {
            blank += 1;
            if blank == 1 && !out.is_empty() { out.push('\n'); }
        } else {
            blank = 0;
            out.push_str(&l);
            out.push('\n');
        }
    }
    out.trim().to_string()
}

fn resolve(base: Option<&str>, href: &str) -> String {
    let h = href.trim();
    if h.starts_with("http://") || h.starts_with("https://") || h.starts_with("mailto:") || h.starts_with('#') { return h.to_string(); }
    let Some(base) = base else { return h.to_string() };
    let Some((scheme, rest)) = base.split_once("://") else { return h.to_string() };
    let host = rest.split('/').next().unwrap_or("");
    if let Some(p) = h.strip_prefix("//") { return format!("{scheme}://{p}"); }
    if h.starts_with('/') { return format!("{scheme}://{host}{h}"); }
    let path = rest[host.len()..].split(['?', '#']).next().unwrap_or("/");
    let dir = path.rsplit_once('/').map(|(d, _)| d).unwrap_or("");
    let mut parts: Vec<&str> = dir.split('/').filter(|x| !x.is_empty()).collect();
    for seg in h.split('/') {
        match seg { "." | "" => {}, ".." => { parts.pop(); }, s => parts.push(s) }
    }
    format!("{scheme}://{host}/{}", parts.join("/"))
}

/// Markdown of an element (or the document): headings, paragraphs, lists, links, images, code, quotes and tables.
pub fn to_markdown(root: NodeRef<Node>, base: Option<&str>) -> String {
    let mut out = String::new();
    md(root, base, &mut out, 0);
    let mut s = String::new();
    let mut blank = 0;
    for line in out.lines() {
        if line.trim().is_empty() {
            blank += 1;
            if blank == 1 && !s.is_empty() { s.push('\n'); }
        } else {
            blank = 0;
            s.push_str(line.trim_end());
            s.push('\n');
        }
    }
    s.trim().to_string()
}

fn inline_text(n: NodeRef<Node>) -> String {
    let mut t = String::new();
    for d in n.descendants() {
        if let Node::Text(x) = d.value() { t.push_str(x); }
    }
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn md(n: NodeRef<Node>, base: Option<&str>, out: &mut String, list_depth: usize) {
    match n.value() {
        Node::Text(t) => {
            let collapsed: String = t.split_whitespace().collect::<Vec<_>>().join(" ");
            if !collapsed.is_empty() {
                if t.starts_with(char::is_whitespace) && !out.ends_with([' ', '\n']) { out.push(' '); }
                out.push_str(&collapsed);
                if t.ends_with(char::is_whitespace) { out.push(' '); }
            }
        }
        Node::Element(e) => {
            let name = e.name();
            if SKIP.contains(&name) { return; }
            let kids = |out: &mut String, depth| for c in n.children() { md(c, base, out, depth); };
            match name {
                "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => {
                    let lvl = name[1..].parse::<usize>().unwrap_or(1);
                    out.push_str(&format!("\n\n{} {}\n\n", "#".repeat(lvl), inline_text(n)));
                }
                "br" => out.push('\n'),
                "hr" => out.push_str("\n\n---\n\n"),
                "strong" | "b" => { let t = inline_text(n); if !t.is_empty() { out.push_str(&format!("**{t}**")); } }
                "em" | "i" => { let t = inline_text(n); if !t.is_empty() { out.push_str(&format!("*{t}*")); } }
                "code" => out.push_str(&format!("`{}`", inline_text(n))),
                "pre" => {
                    let mut t = String::new();
                    for d in n.descendants() { if let Node::Text(x) = d.value() { t.push_str(x); } }
                    out.push_str(&format!("\n\n```\n{}\n```\n\n", t.trim_end()));
                }
                "a" => {
                    let t = inline_text(n);
                    match e.attr("href") {
                        Some(h) if !t.is_empty() && !h.starts_with("javascript:") => out.push_str(&format!("[{t}]({})", resolve(base, h))),
                        _ => out.push_str(&t),
                    }
                }
                "img" => {
                    if let Some(src) = e.attr("src") {
                        out.push_str(&format!("![{}]({})", e.attr("alt").unwrap_or(""), resolve(base, src)));
                    }
                }
                "ul" | "ol" => {
                    out.push('\n');
                    let mut i = 0;
                    for c in n.children() {
                        if let Node::Element(ce) = c.value() {
                            if ce.name() == "li" {
                                i += 1;
                                let mark = if name == "ol" { format!("{i}.") } else { "-".into() };
                                out.push_str(&format!("\n{}{} ", "  ".repeat(list_depth), mark));
                                for g in c.children() { md(g, base, out, list_depth + 1); }
                                continue;
                            }
                        }
                        md(c, base, out, list_depth);
                    }
                    out.push('\n');
                }
                "blockquote" => {
                    let mut inner = String::new();
                    kids(&mut inner, list_depth);
                    out.push_str("\n\n");
                    for l in inner.trim().lines() { out.push_str(&format!("> {l}\n")); }
                    out.push('\n');
                }
                "table" => {
                    let rows: Vec<Vec<String>> = n.descendants().filter(|d| matches!(d.value(), Node::Element(x) if x.name() == "tr"))
                        .map(|tr| tr.children().filter(|c| matches!(c.value(), Node::Element(x) if x.name() == "td" || x.name() == "th"))
                            .map(|c| inline_text(c).replace('|', "\\|")).collect()).filter(|r: &Vec<String>| !r.is_empty()).collect();
                    if let Some(first) = rows.first() {
                        out.push_str("\n\n");
                        out.push_str(&format!("| {} |\n|{}\n", first.join(" | "), " --- |".repeat(first.len())));
                        for r in &rows[1..] { out.push_str(&format!("| {} |\n", r.join(" | "))); }
                        out.push('\n');
                    }
                }
                _ if BLOCK.contains(&name) => { out.push_str("\n\n"); kids(out, list_depth); out.push_str("\n\n"); }
                _ => kids(out, list_depth),
            }
        }
        _ => for c in n.children() { md(c, base, out, list_depth); },
    }
}

/// The main part of a page for Markdown: <main>, else the longest <article>, else <body>.
pub fn main_markdown(doc: &Html, base: Option<&str>) -> String {
    let pick = |q: &str| doc.select(&Selector::parse(q).unwrap()).max_by_key(|e| inline_text(**e).len());
    let root = pick("main").or_else(|| pick("article")).or_else(|| pick("body"));
    match root {
        Some(e) => to_markdown(*e, base),
        None => to_markdown(doc.tree.root(), base),
    }
}

/// One matched element: its text, its Markdown, chosen attributes and its fingerprint.
pub fn element_json(e: ElementRef, base: Option<&str>, with_html: bool) -> Value {
    let mut v = json!({"tag": e.value().name(), "text": inline_text(*e), "markdown": to_markdown(*e, base)});
    let attrs: serde_json::Map<String, Value> = e.value().attrs().filter(|(k, _)| matches!(*k, "href" | "src" | "alt" | "title" | "id" | "class" | "datetime" | "content" | "aria-label"))
        .map(|(k, v)| (k.to_string(), json!(if k == "href" || k == "src" { resolve(base, v) } else { v.to_string() }))).collect();
    if !attrs.is_empty() { v["attrs"] = Value::Object(attrs); }
    if with_html { v["html"] = json!(e.html()); }
    v
}

/// Elements matching a CSS selector. Err: the selector does not parse.
pub fn select<'a>(doc: &'a Html, css: &str) -> Result<Vec<ElementRef<'a>>, String> {
    let sel = Selector::parse(css).map_err(|e| format!("the CSS selector {css:?} does not parse: {e:?}"))?;
    Ok(doc.select(&sel).collect())
}

/// Every link on the page: text and absolute address, once each.
pub fn links(doc: &Html, base: Option<&str>) -> Vec<Value> {
    let mut seen = std::collections::HashSet::new();
    doc.select(&Selector::parse("a[href]").unwrap()).filter_map(|a| {
        let href = resolve(base, a.value().attr("href")?);
        if href.starts_with('#') || href.starts_with("javascript:") || !seen.insert(href.clone()) { return None; }
        Some(json!({"text": inline_text(*a), "url": href}))
    }).collect()
}

// ------------------------------------------------------------------------------------- adaptive re-finding

/// What an element looked like, to find it again after the page changed: tag, id, classes, its own attributes'
/// names, the start of its text, and the tags of its ancestors.
pub fn fingerprint(e: ElementRef) -> Value {
    let path: Vec<String> = e.ancestors().filter_map(|a| match a.value() { Node::Element(x) => Some(x.name().to_string()), _ => None }).take(6).collect();
    json!({"tag": e.value().name(), "id": e.value().id(), "classes": e.value().classes().collect::<Vec<_>>(),
           "attrs": e.value().attrs().map(|(k, _)| k).filter(|k| *k != "class" && *k != "id" && *k != "style").collect::<Vec<_>>(),
           "text": inline_text(*e).chars().take(80).collect::<String>(), "path": path})
}

fn jaccard(a: &[String], b: &[String]) -> f64 {
    if a.is_empty() && b.is_empty() { return 1.0; }
    let inter = a.iter().filter(|x| b.contains(x)).count() as f64;
    let union = (a.len() + b.len()) as f64 - inter;
    if union == 0.0 { 0.0 } else { inter / union }
}

fn words(s: &str) -> Vec<String> {
    s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 1).map(str::to_string).collect()
}

fn strs(v: &Value) -> Vec<String> {
    v.as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect()).unwrap_or_default()
}

/// How alike an element is to a fingerprint, 0..1.
pub fn similarity(fp: &Value, e: ElementRef) -> f64 {
    let now = fingerprint(e);
    let mut score = 0.0;
    let mut total = 0.0;
    let mut part = |w: f64, s: f64| { score += w * s; total += w; };
    part(2.0, if fp["tag"] == now["tag"] { 1.0 } else { 0.0 });
    if fp["id"].is_string() { part(2.0, if fp["id"] == now["id"] { 1.0 } else { 0.0 }); }
    part(2.0, jaccard(&strs(&fp["classes"]), &strs(&now["classes"])));
    part(1.0, jaccard(&strs(&fp["attrs"]), &strs(&now["attrs"])));
    let (ft, nt) = (fp["text"].as_str().unwrap_or(""), now["text"].as_str().unwrap_or(""));
    if !ft.is_empty() { part(3.0, if ft == nt { 1.0 } else { jaccard(&words(ft), &words(nt)) }); }
    part(1.5, jaccard(&strs(&fp["path"]), &strs(&now["path"])));
    if total == 0.0 { 0.0 } else { score / total }
}

/// The elements most like the remembered fingerprints (each at least `min`), best first, at most one per fingerprint.
pub fn relocate<'a>(doc: &'a Html, fps: &[Value], min: f64) -> Vec<(ElementRef<'a>, f64)> {
    let all: Vec<ElementRef> = doc.select(&Selector::parse("body *").unwrap()).collect();
    let mut out: Vec<(ElementRef, f64)> = Vec::new();
    for fp in fps {
        let best = all.iter().filter(|e| e.value().name() == fp["tag"].as_str().unwrap_or("")).map(|e| (*e, similarity(fp, *e)))
            .filter(|(_, s)| *s >= min).max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
        if let Some((e, s)) = best {
            if !out.iter().any(|(o, _)| o.id() == e.id()) { out.push((e, s)); }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: &str = r#"<html><head><title>T</title><style>p{color:red}</style></head><body>
      <nav><a href="/">Home</a></nav>
      <main><h1>Kiln notes</h1><p>We fired at <b>1200 C</b> for <a href="log.html">six hours</a>.</p>
      <ul><li>Cone 6</li><li>Cone 8</li></ul>
      <table><tr><th>Day</th><th>Temp</th></tr><tr><td>Mon</td><td>900</td></tr></table>
      <div class="price-box"><span class="price">$12</span></div></main>
      <script>alert(1)</script></body></html>"#;

    #[test]
    fn markdown_keeps_structure_and_absolute_links() {
        let doc = Html::parse_document(PAGE);
        let m = main_markdown(&doc, Some("https://ex.org/blog/post"));
        assert!(m.starts_with("# Kiln notes"), "{m}");
        assert!(m.contains("**1200 C**") && m.contains("[six hours](https://ex.org/blog/log.html)"), "{m}");
        assert!(m.contains("- Cone 6") && m.contains("| Day | Temp |") && m.contains("| Mon | 900 |"), "{m}");
        assert!(!m.contains("alert") && !m.contains("Home"), "scripts and the nav are left out: {m}");
    }

    #[test]
    fn selectors_extract_and_bad_ones_are_errors() {
        let doc = Html::parse_document(PAGE);
        let hits = select(&doc, "span.price").unwrap();
        assert_eq!(hits.len(), 1);
        let v = element_json(hits[0], None, false);
        assert_eq!(v["text"], "$12");
        assert!(select(&doc, "span[[").is_err());
        let ls = links(&doc, Some("https://ex.org/a/b"));
        assert!(ls.iter().any(|l| l["url"] == "https://ex.org/"));
    }

    #[test]
    fn visible_text_skips_scripts_and_styles() {
        let doc = Html::parse_document(PAGE);
        let t = visible_text(&doc);
        assert!(t.contains("Kiln notes") && !t.contains("alert") && !t.contains("color:red"), "{t}");
    }

    #[test]
    fn an_element_is_found_again_after_its_class_changes() {
        let before = Html::parse_document(PAGE);
        let fp = fingerprint(select(&before, "span.price").unwrap()[0]);
        // the site renamed the class and moved the box: the old selector finds nothing
        let after = Html::parse_document(r#"<html><body><main><h1>Kiln notes</h1><section><div class="cost-wrap">
            <span class="cost amount">$12</span></div></section><span class="note">Free shipping</span></main></body></html>"#);
        assert!(select(&after, "span.price").unwrap().is_empty());
        let found = relocate(&after, &[fp], 0.45);
        assert_eq!(found.len(), 1);
        assert_eq!(inline_text(*found[0].0), "$12", "score {}", found[0].1);
    }

    #[test]
    fn relative_links_resolve() {
        assert_eq!(resolve(Some("https://a.b/x/y/z.html"), "../q"), "https://a.b/x/q");
        assert_eq!(resolve(Some("https://a.b/x/"), "//c.d/e"), "https://c.d/e");
        assert_eq!(resolve(Some("https://a.b/x/"), "/r"), "https://a.b/r");
    }
}
