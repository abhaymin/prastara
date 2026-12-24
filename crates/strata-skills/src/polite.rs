//! The rules of the shared fetch path, kept pure so they can be tested: robots.txt (RFC 9309: groups by user agent,
//! the longest matching rule wins, Allow wins a tie, `*` and `$` patterns, Crawl-delay), a per-host rate limiter and a
//! small time-limited cache. The server's fetch_url uses them for every page a model, a skill or a person reads.

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// The product token robots.txt groups are matched against.
pub const ROBOTS_TOKEN: &str = "prastara";

/// The honest User-Agent: the product, its version and where to read about it. No personal data.
pub fn user_agent(version: &str) -> String {
    format!("Prastara/{version} (+https://github.com/abhaymin/prastara; polite fetch: obeys robots.txt, rate-limited)")
}

#[derive(Debug, Clone, Default)]
struct Group {
    agents: Vec<String>,
    rules: Vec<(bool, String)>, // (allow, pattern)
    crawl_delay: Option<f64>,
}

/// A parsed robots.txt.
#[derive(Debug, Clone, Default)]
pub struct Robots {
    groups: Vec<Group>,
    /// the whole site is off limits (robots.txt answered 401/403 in a way that means "no robots")
    deny_all: bool,
}

impl Robots {
    /// No robots.txt (404 and the like): everything is allowed.
    pub fn allow_all() -> Robots { Robots::default() }

    /// robots.txt could not be read because the server refused (401/403): treat the site as closed to robots. A 5xx is
    /// "unreachable", also treated as closed until it can be read (RFC 9309 2.3.1.4).
    pub fn deny_all() -> Robots { Robots { groups: vec![], deny_all: true } }

    pub fn parse(text: &str) -> Robots {
        let mut groups: Vec<Group> = Vec::new();
        let mut cur: Option<Group> = None;
        let mut last_was_agent = false;
        for raw in text.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            let Some((k, v)) = line.split_once(':') else { continue };
            let k = k.trim().to_ascii_lowercase();
            let v = v.trim();
            match k.as_str() {
                "user-agent" => {
                    if !last_was_agent {
                        if let Some(g) = cur.take() { groups.push(g); }
                        cur = Some(Group::default());
                    }
                    if let Some(g) = cur.as_mut() { g.agents.push(v.to_ascii_lowercase()); }
                    last_was_agent = true;
                }
                "allow" | "disallow" => {
                    last_was_agent = false;
                    if let Some(g) = cur.as_mut() {
                        // an empty Disallow allows everything: no rule
                        if !v.is_empty() { g.rules.push((k == "allow", v.to_string())); }
                    }
                }
                "crawl-delay" => {
                    last_was_agent = false;
                    if let (Some(g), Ok(d)) = (cur.as_mut(), v.parse::<f64>()) { g.crawl_delay = Some(d); }
                }
                _ => { last_was_agent = false; }
            }
        }
        if let Some(g) = cur.take() { groups.push(g); }
        Robots { groups, deny_all: false }
    }

    /// The group for our token: the one naming it (as a prefix of the product token, case-insensitive), else `*`.
    fn group(&self, token: &str) -> Option<&Group> {
        let t = token.to_ascii_lowercase();
        self.groups.iter().find(|g| g.agents.iter().any(|a| a != "*" && t.starts_with(a.as_str())))
            .or_else(|| self.groups.iter().find(|g| g.agents.iter().any(|a| a == "*")))
    }

    /// May `path` (path and query, starting with /) be fetched?
    pub fn allowed(&self, token: &str, path: &str) -> bool {
        if self.deny_all { return false; }
        if path == "/robots.txt" { return true; }
        let Some(g) = self.group(token) else { return true };
        let mut best: Option<(usize, bool)> = None;
        for (allow, pat) in &g.rules {
            if let Some(len) = match_len(pat, path) {
                best = match best {
                    Some((l, a)) if l > len || (l == len && a) => Some((l, a)),
                    _ => Some((len, *allow)),
                };
            }
        }
        best.is_none_or(|(_, a)| a)
    }

    /// The Crawl-delay for our token, if any.
    pub fn crawl_delay(&self, token: &str) -> Option<Duration> {
        self.group(token).and_then(|g| g.crawl_delay).filter(|d| d.is_finite() && *d >= 0.0).map(Duration::from_secs_f64)
    }
}

/// If `pat` matches the start of `path`, the pattern's length (its specificity). `*` matches any run, `$` ends.
fn match_len(pat: &str, path: &str) -> Option<usize> {
    let anchored = pat.ends_with('$');
    let p = if anchored { &pat[..pat.len() - 1] } else { pat };
    fn go(p: &[u8], s: &[u8], anchored: bool) -> bool {
        match p.split_first() {
            None => !anchored || s.is_empty(),
            Some((b'*', rest)) => (0..=s.len()).any(|i| go(rest, &s[i..], anchored)),
            Some((c, rest)) => s.first() == Some(c) && go(rest, &s[1..], anchored),
        }
    }
    // robots paths compare percent-decoded-insensitively in practice; compare as given
    go(p.as_bytes(), path.as_bytes(), anchored).then_some(pat.len())
}

/// A per-host limiter: each host is asked at most once per interval (its Crawl-delay when larger).
#[derive(Default)]
pub struct RateLimiter {
    next: HashMap<String, Instant>,
}

impl RateLimiter {
    /// Reserve the next slot for `host` at or after `now`; returns how long to wait before sending.
    pub fn reserve(&mut self, host: &str, interval: Duration, now: Instant) -> Duration {
        let at = self.next.get(host).copied().filter(|t| *t > now).unwrap_or(now);
        self.next.insert(host.to_string(), at + interval);
        // forget hosts that are long idle so the map stays small
        if self.next.len() > 4096 {
            self.next.retain(|_, t| *t + Duration::from_secs(3600) > now);
        }
        at - now
    }
}

/// A small cache whose entries live `ttl`, holding at most `cap` entries (the oldest go first).
pub struct TtlCache<V> {
    ttl: Duration,
    cap: usize,
    map: HashMap<String, (Instant, V)>,
}

impl<V: Clone> TtlCache<V> {
    pub fn new(ttl: Duration, cap: usize) -> Self { TtlCache { ttl, cap: cap.max(1), map: HashMap::new() } }

    pub fn get(&self, key: &str, now: Instant) -> Option<V> {
        self.map.get(key).filter(|(t, _)| now.duration_since(*t) < self.ttl).map(|(_, v)| v.clone())
    }

    pub fn put(&mut self, key: &str, v: V, now: Instant) {
        if self.map.len() >= self.cap && !self.map.contains_key(key) {
            self.map.retain(|_, (t, _)| now.duration_since(*t) < self.ttl);
            if self.map.len() >= self.cap {
                if let Some(oldest) = self.map.iter().min_by_key(|(_, (t, _))| *t).map(|(k, _)| k.clone()) {
                    self.map.remove(&oldest);
                }
            }
        }
        self.map.insert(key.to_string(), (now, v));
    }

    pub fn len(&self) -> usize { self.map.len() }
    pub fn is_empty(&self) -> bool { self.map.is_empty() }
}

/// The host and the path-with-query of an http(s) address, or None.
pub fn host_and_path(url: &str) -> Option<(String, String)> {
    let rest = url.strip_prefix("https://").or_else(|| url.strip_prefix("http://"))?;
    let (hostport, path) = match rest.find(['/', '?', '#']) {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, "/"),
    };
    let host = hostport.rsplit_once('@').map(|(_, h)| h).unwrap_or(hostport).to_ascii_lowercase();
    let path = path.split('#').next().unwrap_or("/");
    let path = if path.starts_with('?') { format!("/{path}") } else if path.is_empty() { "/".into() } else { path.to_string() };
    (!host.is_empty()).then_some((host, path))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ROBOTS: &str = "
# comments are ignored
User-agent: *
Disallow: /private/
Allow: /private/open$
Disallow: /*.pdf$
Crawl-delay: 2

User-agent: BadBot
User-agent: OtherBot
Disallow: /

User-agent: Prastara
Disallow: /no-prastara
";

    #[test]
    fn our_own_group_wins_over_the_star_group() {
        let r = Robots::parse(ROBOTS);
        assert!(!r.allowed("Prastara", "/no-prastara/x"));
        // our group has no /private rule: the * group does not apply once ours exists
        assert!(r.allowed("prastara", "/private/thing"));
        assert!(r.crawl_delay("prastara").is_none());
    }

    #[test]
    fn the_star_group_longest_match_and_anchors() {
        let r = Robots::parse(ROBOTS);
        let t = "someoneelse";
        assert!(!r.allowed(t, "/private/a"));
        assert!(r.allowed(t, "/private/open"), "the longer Allow wins");
        assert!(!r.allowed(t, "/private/open/more"), "$ anchors the Allow");
        assert!(!r.allowed(t, "/files/a.pdf") && r.allowed(t, "/files/a.pdf?x=1"));
        assert!(r.allowed(t, "/public"));
        assert_eq!(r.crawl_delay(t), Some(Duration::from_secs(2)));
        // grouped agents share the rules
        assert!(!r.allowed("otherbot", "/anything"));
    }

    #[test]
    fn missing_denied_and_empty_files() {
        assert!(Robots::allow_all().allowed("prastara", "/x"));
        assert!(!Robots::deny_all().allowed("prastara", "/x"));
        assert!(Robots::parse("User-agent: *\nDisallow:\n").allowed("prastara", "/x"), "an empty Disallow allows all");
        assert!(!Robots::parse("User-agent: *\nDisallow: /\n").allowed("prastara", "/x"));
        assert!(Robots::parse("User-agent: *\nDisallow: /\n").allowed("prastara", "/robots.txt"));
        // allow wins a tie of equal length
        assert!(Robots::parse("User-agent: *\nDisallow: /a\nAllow: /a\n").allowed("prastara", "/a"));
    }

    #[test]
    fn the_rate_limiter_spaces_requests_per_host() {
        let mut l = RateLimiter::default();
        let t0 = Instant::now();
        let s = Duration::from_secs(1);
        assert_eq!(l.reserve("a.org", s, t0), Duration::ZERO);
        assert_eq!(l.reserve("a.org", s, t0), s);
        assert_eq!(l.reserve("a.org", s, t0), 2 * s);
        assert_eq!(l.reserve("b.org", s, t0), Duration::ZERO, "another host is not held up");
        assert_eq!(l.reserve("a.org", s, t0 + 5 * s), Duration::ZERO, "after a pause the host is free again");
    }

    #[test]
    fn the_cache_expires_and_is_bounded() {
        let mut c = TtlCache::new(Duration::from_secs(10), 2);
        let t0 = Instant::now();
        c.put("a", 1, t0);
        assert_eq!(c.get("a", t0 + Duration::from_secs(5)), Some(1));
        assert_eq!(c.get("a", t0 + Duration::from_secs(11)), None);
        c.put("b", 2, t0 + Duration::from_secs(1));
        c.put("c", 3, t0 + Duration::from_secs(2));
        assert_eq!(c.len(), 2);
        assert_eq!(c.get("a", t0 + Duration::from_secs(2)), None, "the oldest went first");
    }

    #[test]
    fn hosts_and_paths() {
        assert_eq!(host_and_path("https://Ex.org/a?b=1#c"), Some(("ex.org".into(), "/a?b=1".into())));
        assert_eq!(host_and_path("http://ex.org"), Some(("ex.org".into(), "/".into())));
        assert_eq!(host_and_path("http://ex.org?q"), Some(("ex.org".into(), "/?q".into())));
        assert_eq!(host_and_path("ftp://x"), None);
        assert!(user_agent("0.2.0").starts_with("Prastara/0.2.0 (+https://github.com/abhaymin/prastara"));
    }
}
