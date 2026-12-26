//! Text to Kokoro's phonemes, in Rust.
//!
//! - English: misaki's lexicons (us_gold.json, then us_silver.json; github.com/hexgrad/misaki, Apache-2.0, kept beside
//!   the model), their capitalised forms added as misaki does, its special cases for the small words (a, an, the,
//!   to, in, I) decided by whether the next word starts with a vowel, its -s, -ed and -ing rules for words the
//!   lexicons only have the stem of, and numbers read out as words. A word the lexicons do not know is spelled out
//!   letter by letter (misaki hands those to espeak-ng, which is GPL C and not part of Prastara).
//! - Hindi: Devanagari to IPA by rule (consonants, vowel signs, virama, nukta, anusvara and candrabindu as
//!   nasalisation, the inherent schwa dropped at the end of a word and between a vowel and a consonant followed by a
//!   vowel), close to what espeak-ng gives Kokoro's Hindi voices but not identical to it.

use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;

pub struct English {
    words: HashMap<String, Value>,
}

const VOWELS: &str = "AIOQWYaiuæɑɒɔəɛɜɪʊʌᵻ";

fn first_phone_is_vowel(ps: &str) -> bool {
    ps.chars().find(|c| !matches!(c, 'ˈ' | 'ˌ')).is_some_and(|c| VOWELS.contains(c))
}

impl English {
    pub fn load(dir: &Path) -> anyhow::Result<English> {
        let mut words: HashMap<String, Value> = HashMap::new();
        for f in ["us_silver.json", "us_gold.json"] {
            let v: Value = serde_json::from_slice(&std::fs::read(dir.join("misaki").join(f))?)?;
            if let Some(o) = v.as_object() {
                // misaki's grow_dictionary: lower-case words also as Capitalised, Capitalised also as lower-case
                for (k, val) in o {
                    if k.chars().count() < 2 {
                        continue;
                    }
                    let lower = k.to_lowercase();
                    let cap = capitalise(&lower);
                    if *k == lower && *k != cap {
                        words.entry(cap).or_insert(val.clone());
                    } else if *k == cap {
                        words.entry(lower).or_insert(val.clone());
                    }
                }
                for (k, val) in o {
                    words.insert(k.clone(), val.clone()); // the gold file, read last, wins
                }
            }
        }
        Ok(English { words })
    }

    fn get(&self, w: &str) -> Option<String> {
        match self.words.get(w)? {
            Value::String(s) => Some(s.clone()),
            Value::Object(o) => o.get("DEFAULT").and_then(|v| v.as_str()).map(str::to_string),
            _ => None,
        }
    }

    fn known(&self, w: &str) -> bool {
        self.get(w).is_some() || self.get(&w.to_lowercase()).is_some()
    }

    fn lookup(&self, w: &str) -> Option<String> {
        self.get(w).or_else(|| self.get(&w.to_lowercase())).or_else(|| self.get(&capitalise(&w.to_lowercase())))
    }

    /// One word's phonemes (`next_vowel`: whether the next word starts with a vowel sound).
    pub fn word(&self, w: &str, next_vowel: Option<bool>) -> String {
        let lw = w.to_lowercase();
        match lw.as_str() {
            "a" => return "ɐ".into(),
            "an" => return "ɐn".into(),
            "the" => return if next_vowel == Some(true) { "ði".into() } else { "ðə".into() },
            "to" => return match next_vowel { None => self.lookup("to").unwrap_or("tˈu".into()), Some(false) => "tə".into(), Some(true) => "tʊ".into() },
            "in" => return "ɪn".into(),
            _ => {}
        }
        if w == "I" {
            return "ˌI".into();
        }
        if w.chars().all(|c| c.is_ascii_digit()) {
            return number_words(w).split(' ').map(|x| self.word(x, None)).collect::<Vec<_>>().join(" ");
        }
        if let Some(p) = self.lookup(w) {
            return p;
        }
        if let Some(p) = self.suffixed(&lw) {
            return p;
        }
        // spelled out
        lw.chars().filter(|c| c.is_ascii_alphabetic()).filter_map(|c| self.get(&c.to_ascii_uppercase().to_string())
            .or_else(|| LETTERS.iter().find(|l| l.0 == c).map(|l| l.1.to_string()))).collect::<Vec<_>>().join("")
    }

    fn suffixed(&self, w: &str) -> Option<String> {
        let n = w.len();
        if n >= 3 && w.ends_with('s') {
            let stem = if !w.ends_with("ss") && self.known(&w[..n - 1]) { Some(w[..n - 1].to_string()) }
                else if (w.ends_with("'s") || (n > 4 && w.ends_with("es") && !w.ends_with("ies"))) && self.known(&w[..n - 2]) { Some(w[..n - 2].to_string()) }
                else if n > 4 && w.ends_with("ies") && self.known(&format!("{}y", &w[..n - 3])) { Some(format!("{}y", &w[..n - 3])) }
                else { None };
            if let Some(p) = stem.and_then(|s| self.lookup(&s)) {
                let last = p.chars().last().unwrap_or(' ');
                return Some(if "ptkfθ".contains(last) { format!("{p}s") } else if "szʃʒʧʤ".contains(last) { format!("{p}ᵻz") } else { format!("{p}z") });
            }
        }
        if n >= 4 && w.ends_with('d') {
            let stem = if !w.ends_with("dd") && self.known(&w[..n - 1]) { Some(&w[..n - 1]) }
                else if n > 4 && w.ends_with("ed") && !w.ends_with("eed") && self.known(&w[..n - 2]) { Some(&w[..n - 2]) } else { None };
            if let Some(p) = stem.and_then(|s| self.lookup(s)) {
                let last = p.chars().last().unwrap_or(' ');
                return Some(if "pkfθʃsʧ".contains(last) { format!("{p}t") } else if last == 'd' { format!("{p}ᵻd") }
                            else if last != 't' { format!("{p}d") } else { format!("{p}ᵻd") });
            }
        }
        if n >= 5 && w.ends_with("ing") {
            let stem = if n > 5 && self.known(&w[..n - 3]) { Some(w[..n - 3].to_string()) }
                else if self.known(&format!("{}e", &w[..n - 3])) { Some(format!("{}e", &w[..n - 3])) }
                else if n > 5 && w.as_bytes()[n - 4] == w.as_bytes()[n - 5] && self.known(&w[..n - 4]) { Some(w[..n - 4].to_string()) } else { None };
            if let Some(p) = stem.and_then(|s| self.lookup(&s)) {
                return Some(format!("{p}ɪŋ"));
            }
        }
        None
    }

    /// A sentence's phonemes: words joined by spaces, punctuation kept as Kokoro reads it.
    pub fn phonemes(&self, text: &str) -> String {
        let toks = tokenize(text);
        let mut out = String::new();
        for (i, t) in toks.iter().enumerate() {
            match t {
                Tok::Punct(p) => {
                    let p = match *p { '-' | '–' => '—', '‘' | '’' => '\'', c => c };
                    if p == '\'' {
                        continue;
                    }
                    if p == '“' || p == '"' || p == '(' {
                        if !out.is_empty() && !out.ends_with(' ') { out.push(' '); }
                    }
                    out.push(p);
                }
                Tok::Word(w) => {
                    let next = toks[i + 1..].iter().find_map(|t| if let Tok::Word(n) = t { Some(n) } else { None });
                    let nv = next.map(|n| first_phone_is_vowel(&self.word(n, None)));
                    let nv = if toks.get(i + 1).is_some_and(|t| matches!(t, Tok::Punct('.' | '!' | '?' | ';' | ':' | ','))) { None } else { nv };
                    if !out.is_empty() && !out.ends_with(' ') && !out.ends_with('“') && !out.ends_with('(') && !out.ends_with('"') {
                        out.push(' ');
                    }
                    out.push_str(&self.word(w, nv));
                }
            }
        }
        out.trim().to_string()
    }
}

const LETTERS: &[(char, &str)] = &[('a', "ˈA"), ('b', "bˈi"), ('c', "sˈi"), ('d', "dˈi"), ('e', "ˈi"), ('f', "ˈɛf"), ('g', "ʤˈi"),
    ('h', "ˈAʧ"), ('i', "ˈI"), ('j', "ʤˈA"), ('k', "kˈA"), ('l', "ˈɛl"), ('m', "ˈɛm"), ('n', "ˈɛn"), ('o', "ˈO"), ('p', "pˈi"),
    ('q', "kjˈu"), ('r', "ˈɑɹ"), ('s', "ˈɛs"), ('t', "tˈi"), ('u', "jˈu"), ('v', "vˈi"), ('w', "dˈʌbᵊlju"), ('x', "ˈɛks"),
    ('y', "wˈI"), ('z', "zˈi")];

fn capitalise(s: &str) -> String {
    let mut c = s.chars();
    match c.next() { Some(f) => f.to_uppercase().collect::<String>() + c.as_str(), None => String::new() }
}

#[derive(Debug, PartialEq)]
enum Tok {
    Word(String),
    Punct(char),
}

fn tokenize(text: &str) -> Vec<Tok> {
    let mut v = Vec::new();
    let mut w = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() || (c == '\'' && !w.is_empty()) {
            w.push(c);
        } else {
            if !w.is_empty() {
                v.push(Tok::Word(std::mem::take(&mut w).trim_end_matches('\'').to_string()));
            }
            if ".,!?;:—…\"“”()-–".contains(c) {
                v.push(Tok::Punct(c));
            }
        }
    }
    if !w.is_empty() {
        v.push(Tok::Word(w));
    }
    v
}

/// An integer in English words ("2023" -> "two thousand twenty three").
pub fn number_words(d: &str) -> String {
    let n: u64 = match d.parse() { Ok(n) => n, Err(_) => return d.chars().map(|c| digit(c)).collect::<Vec<_>>().join(" ") };
    if d.len() > 1 && d.starts_with('0') {
        return d.chars().map(digit).collect::<Vec<_>>().join(" ");
    }
    fn under_1000(n: u64) -> Vec<&'static str> {
        const ONES: [&str; 20] = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
            "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"];
        const TENS: [&str; 10] = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"];
        let mut v = Vec::new();
        if n >= 100 {
            v.push(ONES[(n / 100) as usize]);
            v.push("hundred");
        }
        let r = n % 100;
        if r >= 20 {
            v.push(TENS[(r / 10) as usize]);
            if r % 10 > 0 { v.push(ONES[(r % 10) as usize]); }
        } else if r > 0 || n == 0 {
            v.push(ONES[r as usize]);
        }
        v
    }
    if n == 0 {
        return "zero".into();
    }
    let mut parts = Vec::new();
    let mut n = n;
    for (scale, name) in [(1_000_000_000u64, "billion"), (1_000_000, "million"), (1000, "thousand")] {
        if n >= scale {
            parts.extend(under_1000(n / scale));
            parts.push(name);
            n %= scale;
        }
    }
    if n > 0 {
        parts.extend(under_1000(n));
    }
    parts.join(" ")
}

fn digit(c: char) -> &'static str {
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"].get(c.to_digit(10).unwrap_or(0) as usize).copied().unwrap_or("")
}

// ------------------------------------------------------------------------------------------------------------ Hindi

fn hi_consonant(c: char) -> Option<&'static str> {
    Some(match c {
        'क' => "k", 'ख' => "kʰ", 'ग' => "ɡ", 'घ' => "ɡʰ", 'ङ' => "ŋ", 'च' => "ʧ", 'छ' => "ʧʰ", 'ज' => "ʤ", 'झ' => "ʤʰ", 'ञ' => "ɲ",
        'ट' => "ʈ", 'ठ' => "ʈʰ", 'ड' => "ɖ", 'ढ' => "ɖʰ", 'ण' => "ɳ", 'त' => "t", 'थ' => "tʰ", 'द' => "d", 'ध' => "dʰ", 'न' => "n",
        'प' => "p", 'फ' => "pʰ", 'ब' => "b", 'भ' => "bʰ", 'म' => "m", 'य' => "j", 'र' => "ɾ", 'ल' => "l", 'व' => "ʋ", 'श' => "ʃ",
        'ष' => "ʂ", 'स' => "s", 'ह' => "ɦ", 'ळ' => "ɭ", '\u{958}' => "q", '\u{959}' => "x", '\u{95A}' => "ɣ", '\u{95B}' => "z", '\u{95C}' => "ɽ", '\u{95D}' => "ɽʰ",
        '\u{95E}' => "f", '\u{95F}' => "j",
        _ => return None,
    })
}

fn hi_nukta(c: char) -> Option<&'static str> {
    Some(match c { 'क' => "q", 'ख' => "x", 'ग' => "ɣ", 'ज' => "z", 'ड' => "ɽ", 'ढ' => "ɽʰ", 'फ' => "f", _ => return None })
}

fn hi_vowel(c: char) -> Option<&'static str> {
    Some(match c {
        'अ' => "ə", 'आ' => "aː", 'इ' => "ɪ", 'ई' => "iː", 'उ' => "ʊ", 'ऊ' => "uː", 'ऋ' => "ɾɪ", 'ए' => "eː", 'ऐ' => "ɛː", 'ओ' => "oː",
        'औ' => "ɔː", 'ऑ' => "ɒ",
        _ => return None,
    })
}

fn hi_sign(c: char) -> Option<&'static str> {
    Some(match c {
        'ा' => "aː", 'ि' => "ɪ", 'ी' => "iː", 'ु' => "ʊ", 'ू' => "uː", 'ृ' => "ɾɪ", 'े' => "eː", 'ै' => "ɛː", 'ो' => "oː", 'ौ' => "ɔː",
        'ॉ' => "ɒ",
        _ => return None,
    })
}

#[derive(Clone, Debug)]
struct Syl {
    cons: String,
    vowel: String,
    inherent: bool,
}

/// One Devanagari word to IPA.
pub fn hindi_word(w: &str) -> String {
    let cs: Vec<char> = w.chars().collect();
    let mut syls: Vec<Syl> = Vec::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        if let Some(v) = hi_vowel(c) {
            syls.push(Syl { cons: String::new(), vowel: v.into(), inherent: false });
        } else if let Some(mut k) = hi_consonant(c).map(str::to_string) {
            if cs.get(i + 1) == Some(&'़') {
                k = hi_nukta(c).unwrap_or(&k).to_string();
                i += 1;
            }
            match cs.get(i + 1) {
                Some('्') => {
                    syls.push(Syl { cons: k, vowel: String::new(), inherent: false });
                    i += 1;
                }
                Some(s) if hi_sign(*s).is_some() => {
                    syls.push(Syl { cons: k, vowel: hi_sign(*s).unwrap().into(), inherent: false });
                    i += 1;
                }
                _ => syls.push(Syl { cons: k, vowel: "ə".into(), inherent: true }),
            }
        } else if matches!(c, 'ं' | 'ँ') {
            // nasalised vowel (before a stop, a nasal of its place)
            if let Some(last) = syls.last_mut() {
                let next = cs.get(i + 1).and_then(|n| hi_consonant(*n));
                let nasal = match next.and_then(|n| n.chars().next()) {
                    Some('k' | 'ɡ') => Some("ŋ"), Some('ʧ' | 'ʤ') => Some("ɲ"), Some('ʈ' | 'ɖ') => Some("ɳ"), Some('t' | 'd') => Some("n"),
                    Some('p' | 'b') => Some("m"), _ => None,
                };
                if let (Some(n), 'ं') = (nasal, c) {
                    last.vowel.push_str(n);
                } else {
                    last.vowel.push('\u{303}');
                }
                last.inherent = false;
            }
        } else if c == 'ः' {
            if let Some(last) = syls.last_mut() {
                last.vowel.push('ɦ');
            }
        }
        i += 1;
    }
    // the inherent schwa: dropped at the end of a word of two or more syllables, and in V C(ə) C V
    let n = syls.len();
    if n >= 2 && syls[n - 1].inherent {
        syls[n - 1].vowel.clear();
    }
    let mut j = n.saturating_sub(2);
    while j >= 1 {
        let has_v = |s: &Syl| !s.vowel.is_empty();
        if syls[j].inherent && has_v(&syls[j - 1]) && j + 1 < n && has_v(&syls[j + 1]) && !syls[j + 1].cons.is_empty() {
            syls[j].vowel.clear();
            j = j.saturating_sub(2);
            if j == 0 { break; }
            continue;
        }
        j -= 1;
    }
    let body: String = syls.iter().map(|s| format!("{}{}", s.cons, s.vowel)).collect();
    // the stress on the first syllable with a long vowel, else the first
    let stressed = syls.iter().position(|s| s.vowel.contains('ː')).unwrap_or(0);
    let mut out = String::new();
    for (k, s) in syls.iter().enumerate() {
        if k == stressed && syls.len() > 1 {
            out.push('ˈ');
        }
        out.push_str(&s.cons);
        out.push_str(&s.vowel);
    }
    if out.is_empty() { body } else { out }
}

/// Hindi text to IPA: words by rule, punctuation kept (the danda as a full stop).
pub fn hindi(text: &str) -> String {
    let mut out = String::new();
    let mut w = String::new();
    let flush = |w: &mut String, out: &mut String| {
        if !w.is_empty() {
            if !out.is_empty() && !out.ends_with(' ') { out.push(' '); }
            out.push_str(&hindi_word(w));
            w.clear();
        }
    };
    for c in text.chars() {
        if ('\u{0900}'..='\u{097F}').contains(&c) && !matches!(c, '।' | '॥') {
            w.push(c);
        } else {
            flush(&mut w, &mut out);
            let p = match c { '।' | '॥' => Some('.'), ',' | '.' | '!' | '?' | ';' | ':' => Some(c), _ => None };
            if let Some(p) = p {
                out.push(p);
            }
        }
    }
    flush(&mut w, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_read_out() {
        assert_eq!(number_words("2023"), "two thousand twenty three");
        assert_eq!(number_words("105"), "one hundred five");
        assert_eq!(number_words("007"), "zero zero seven");
    }

    #[test]
    fn hindi_words_follow_the_rules() {
        assert_eq!(hindi_word("नमस्ते"), "nəməsˈteː");
        assert_eq!(hindi_word("कमल"), "ˈkəməl");
        assert_eq!(hindi_word("आज"), "ˈaːʤ");
        assert_eq!(hindi_word("हिंदी"), "ɦɪnˈdiː");
        assert_eq!(hindi_word("ज़रूर"), "zəˈɾuːɾ");
        assert_eq!(hindi("नमस्ते। आप"), format!("{}. {}", hindi_word("नमस्ते"), hindi_word("आप")));
    }

    #[test]
    fn words_and_punctuation_are_tokenized() {
        assert_eq!(tokenize("Hi, it's 3."), vec![Tok::Word("Hi".into()), Tok::Punct(','), Tok::Word("it's".into()), Tok::Word("3".into()), Tok::Punct('.')]);
    }
}
