//! The public-figure name list (`check-models/real-person-names/names.tsv`, from Wikidata, CC0): one person per
//! line, tab-separated
//!
//! ```text
//! Q76 <tab> 351 <tab> Barack Obama <tab> Barack Hussein Obama II|Obama|... <tab> hi:बराक ओबामा|bn:...|...
//! ```
//!
//! the Wikidata item, its sitelink count (how many Wikipedias and sister sites have a page on the person: the list
//! holds humans with at least 30), the English label, the English aliases (`|`-separated) and the labels in Hindi,
//! Bengali, Tamil, Telugu, Malayalam, Kannada, Marathi, Gujarati and Punjabi (`lang:label`, `|`-separated). Lines
//! starting with `#` are comments.
//!
//! Lookups are folded ([`fold`]): Unicode compatibility decomposition, combining marks removed, lower case, every run
//! of characters that are not letters or digits made one space. "Beyoncé", "BEYONCE" and "beyonce" are one name.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use tokenizers::tokenizer::Normalizer;

#[derive(Debug, Clone, PartialEq)]
pub struct Person {
    pub qid: String,
    pub sitelinks: u32,
    pub en: String,
}

pub struct NameList {
    pub people: Vec<Person>,
    /// folded name → the person with the most sitelinks of that name
    index: HashMap<String, u32>,
}

/// Names shorter than this (folded) are not indexed: a one- or two-letter alias ("JR", "MJ") would match ordinary text.
pub const MIN_NAME_CHARS: usize = 3;

/// See the module documentation.
pub fn fold(s: &str) -> String {
    let mut n = tokenizers::NormalizedString::from(s);
    n.nfkd();
    let _ = tokenizers::normalizers::strip::StripAccents.normalize(&mut n);
    n.lowercase();
    let mut out = String::with_capacity(s.len());
    let mut gap = false;
    for c in n.get().chars() {
        if c.is_alphanumeric() {
            if gap && !out.is_empty() {
                out.push(' ');
            }
            gap = false;
            out.push(c);
        } else {
            gap = true;
        }
    }
    out
}

impl NameList {
    pub fn parse(text: &str) -> Result<NameList> {
        let mut people = vec![];
        let mut index: HashMap<String, u32> = HashMap::new();
        for (ln, line) in text.lines().enumerate() {
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 3 || !f[0].starts_with('Q') {
                bail!("names line {}: not `Q<id> <tab> sitelinks <tab> label ...`", ln + 1);
            }
            let sitelinks: u32 = f[1].parse().with_context(|| format!("names line {}: sitelinks", ln + 1))?;
            let i = people.len() as u32;
            people.push(Person { qid: f[0].to_string(), sitelinks, en: f[2].to_string() });
            let mut names: Vec<&str> = vec![f[2]];
            if let Some(a) = f.get(3) { names.extend(a.split('|')); }
            if let Some(o) = f.get(4) { names.extend(o.split('|').map(|x| x.split_once(':').map(|(_, l)| l).unwrap_or(x))); }
            for n in names {
                let k = fold(n);
                if k.chars().count() < MIN_NAME_CHARS {
                    continue;
                }
                match index.get(&k) {
                    Some(&j) if people[j as usize].sitelinks >= sitelinks => {}
                    _ => { index.insert(k, i); }
                }
            }
        }
        if people.is_empty() {
            bail!("the name list is empty");
        }
        Ok(NameList { people, index })
    }

    pub fn load(p: &Path) -> Result<NameList> {
        let t = std::fs::read_to_string(p).with_context(|| format!("{}", p.display()))?;
        Self::parse(&t).with_context(|| format!("{}", p.display()))
    }

    /// The person a name (any case, any accents) is the label or an alias of: the one with the most sitelinks.
    pub fn lookup(&self, name: &str) -> Option<&Person> {
        self.index.get(&fold(name)).map(|&i| &self.people[i as usize])
    }

    pub fn names(&self) -> usize {
        self.index.len()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub const LIST: &str = "# test list\nQ1\t200\tAda Lovelace\tAugusta Ada King|Countess of Lovelace\thi:एडा लवलेस\n\
        Q2\t35\tBeyoncé\tBeyonce Knowles|Queen B\t\nQ3\t31\tJ. Doe\tJD\t\nQ4\t90\tAda Lovelace\t\t\n";

    #[test]
    fn names_are_folded_and_the_best_known_wins() {
        let l = NameList::parse(LIST).unwrap();
        assert_eq!(fold("  BEYONCÉ  Knowles!"), "beyonce knowles");
        assert_eq!(fold("J.K. Rowling"), "j k rowling");
        assert_eq!(l.lookup("beyonce").unwrap().qid, "Q2");
        assert_eq!(l.lookup("queen b").unwrap().qid, "Q2");
        assert_eq!(l.lookup("ADA LOVELACE").unwrap().qid, "Q1", "two people of one name: the one with more sitelinks");
        assert_eq!(l.lookup("एडा लवलेस").unwrap().qid, "Q1", "an Indic label");
        assert_eq!(l.lookup("j doe").unwrap().qid, "Q3");
        assert_eq!((l.people.len(), l.names()), (4, 8));
        assert!(l.lookup("JD").is_none(), "too short to index");
        assert!(l.lookup("Ada").is_none(), "no partial names");
        assert!(NameList::parse("x\ty\n").is_err());
        assert!(NameList::parse("").is_err());
    }
}
