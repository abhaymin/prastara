//! Drishti's synthetic pages: Indian-script text drawn as pictures for OCR training (`am2strata-workshop
//! render-pages`). Each page is real text from a corpus, shaped by rustybuzz (HarfBuzz's shaping in Rust: conjuncts,
//! matras and their reordering, the fonts' GSUB/GPOS) and drawn glyph by glyph with ab_glyph from the same font, in
//! one of a few Noto Sans/Serif styles (regular and bold through the variable fonts' `wght` axis, and narrower
//! through `wdth` where the font has it).
//!
//! **A page.** 3 to 15 lines wrapped at words to the page's width (a word wider than a whole line is left out, so
//! is a paragraph with a character the font has no glyph for), the font size, line spacing, margins, ink and paper
//! colours varying; then a slight rotation (the canvas grows to hold the turned page: nothing is cut), paper noise and
//! a slight blur. The canvas is made from the ink's own bounds, so every glyph is inside the picture: the row's
//! answer is exactly the lines drawn, joined with `\n`, and no line is cut at an edge.
//!
//! **Output.** `<out>/<lang>/<lang>-NNNNNN.png` and `<out>/<lang>.jsonl` with the Drishti rows:
//! `{"messages":[{"role":"user","content":"<image>\nRead the text in this picture."},{"role":"assistant","content":
//! "<the text>"}],"images":["<lang>/<lang>-NNNNNN.png"],"source":"render-<lang>","lang":"<lang>"}`. A page depends
//! only on the seed, the language, its number, the fonts and the corpus: the same with any number of threads.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ab_glyph::{Font as _, VariableFont as _};
use anyhow::{anyhow, bail, Context as _, Result};
use serde_json::{json, Value};

/// The question every page's row asks.
pub const PROMPT: &str = "<image>\nRead the text in this picture.";

/// A language and its script.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    Hi,
    Bn,
    Ta,
    Te,
    Ml,
    Kn,
    Gu,
    Pa,
    Or,
    Mr,
}

impl Lang {
    pub const ALL: [Lang; 10] = [Lang::Hi, Lang::Bn, Lang::Ta, Lang::Te, Lang::Ml, Lang::Kn, Lang::Gu, Lang::Pa, Lang::Or, Lang::Mr];

    pub fn from_code(s: &str) -> Result<Self> {
        Lang::ALL.into_iter().find(|l| l.code() == s || l.iso3().contains(&s))
            .ok_or_else(|| anyhow!("--lang {s:?}: one of hi, bn, ta, te, ml, kn, gu, pa, or, mr"))
    }

    pub fn code(&self) -> &'static str {
        match self {
            Lang::Hi => "hi",
            Lang::Bn => "bn",
            Lang::Ta => "ta",
            Lang::Te => "te",
            Lang::Ml => "ml",
            Lang::Kn => "kn",
            Lang::Gu => "gu",
            Lang::Pa => "pa",
            Lang::Or => "or",
            Lang::Mr => "mr",
        }
    }

    /// The three-letter codes a corpus row's `meta.language` may use.
    pub fn iso3(&self) -> &'static [&'static str] {
        match self {
            Lang::Hi => &["hin"],
            Lang::Bn => &["ben"],
            Lang::Ta => &["tam"],
            Lang::Te => &["tel"],
            Lang::Ml => &["mal"],
            Lang::Kn => &["kan"],
            Lang::Gu => &["guj"],
            Lang::Pa => &["pan"],
            Lang::Or => &["ori", "ory"],
            Lang::Mr => &["mar"],
        }
    }

    /// The script's name as the Noto fonts' file names have it.
    pub fn script(&self) -> &'static str {
        match self {
            Lang::Hi | Lang::Mr => "Devanagari",
            Lang::Bn => "Bengali",
            Lang::Ta => "Tamil",
            Lang::Te => "Telugu",
            Lang::Ml => "Malayalam",
            Lang::Kn => "Kannada",
            Lang::Gu => "Gujarati",
            Lang::Pa => "Gurmukhi",
            Lang::Or => "Oriya",
        }
    }

    /// The script's Unicode block.
    pub fn block(&self) -> std::ops::RangeInclusive<u32> {
        match self {
            Lang::Hi | Lang::Mr => 0x0900..=0x097F,
            Lang::Bn => 0x0980..=0x09FF,
            Lang::Pa => 0x0A00..=0x0A7F,
            Lang::Gu => 0x0A80..=0x0AFF,
            Lang::Or => 0x0B00..=0x0B7F,
            Lang::Ta => 0x0B80..=0x0BFF,
            Lang::Te => 0x0C00..=0x0C7F,
            Lang::Kn => 0x0C80..=0x0CFF,
            Lang::Ml => 0x0D00..=0x0D7F,
        }
    }

    /// Whether a paragraph is this script's text: 90 % or more of its letters (and marks) are in the block, and at
    /// least eight of them.
    pub fn is_its_text(&self, s: &str) -> bool {
        let b = self.block();
        let (mut ins, mut letters) = (0usize, 0usize);
        for c in s.chars() {
            if b.contains(&(c as u32)) {
                ins += 1;
                letters += 1;
            } else if c.is_alphabetic() {
                letters += 1;
            }
        }
        ins >= 8 && ins * 10 >= letters * 9
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// fonts
// ---------------------------------------------------------------------------------------------------------------------

/// One way of drawing: a font file and the variable axes' values (none: its default instance).
#[derive(Clone)]
pub struct FontStyle {
    pub name: String,
    pub bytes: Arc<Vec<u8>>,
    pub variations: Vec<([u8; 4], f32)>,
}

impl FontStyle {
    /// The shaping face, at this style's variation.
    pub fn face(&self) -> Result<rustybuzz::Face<'_>> {
        let mut f = rustybuzz::Face::from_slice(&self.bytes, 0).ok_or_else(|| anyhow!("{}: not a font rustybuzz reads", self.name))?;
        if !self.variations.is_empty() {
            let v: Vec<rustybuzz::Variation> = self.variations.iter().map(|(t, v)| rustybuzz::Variation { tag: rustybuzz::ttf_parser::Tag::from_bytes(t), value: *v }).collect();
            f.set_variations(&v);
        }
        Ok(f)
    }

    /// The drawing font, at this style's variation.
    pub fn font(&self) -> Result<ab_glyph::FontRef<'_>> {
        let mut f = ab_glyph::FontRef::try_from_slice(&self.bytes).map_err(|e| anyhow!("{}: {e}", self.name))?;
        for (t, v) in &self.variations {
            f.set_variation(t, *v);
        }
        Ok(f)
    }
}

/// The script's fonts under `dir` (searched below it; file names with `Noto` and the script's name, e.g.
/// `NotoSansDevanagari[wdth,wght].ttf`), each as its regular and bold (wght 700) and, with a `wdth` axis, a narrower
/// (wdth 87.5) regular.
pub fn load_styles(dir: &Path, lang: Lang) -> Result<Vec<FontStyle>> {
    let mut files = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).with_context(|| format!("the fonts folder {}", d.display()))?.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("ttf") || x.eq_ignore_ascii_case("otf")) {
                let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
                if n.contains("noto") && n.contains(&lang.script().to_ascii_lowercase()) && !n.contains("italic") {
                    files.push(p);
                }
            }
        }
    }
    files.sort();
    if files.is_empty() {
        bail!("no Noto {} font under {}", lang.script(), dir.display());
    }
    let mut styles = Vec::new();
    for f in files {
        let bytes = Arc::new(std::fs::read(&f)?);
        let stem = f.file_stem().and_then(|s| s.to_str()).unwrap_or("font").split('[').next().unwrap_or("font").to_string();
        let axes: Vec<[u8; 4]> = {
            let face = rustybuzz::Face::from_slice(&bytes, 0).ok_or_else(|| anyhow!("{}: not a font", f.display()))?;
            face.variation_axes().into_iter().map(|a| a.tag.to_bytes()).collect()
        };
        styles.push(FontStyle { name: format!("{stem}-Regular"), bytes: bytes.clone(), variations: Vec::new() });
        if axes.contains(b"wght") {
            styles.push(FontStyle { name: format!("{stem}-Bold"), bytes: bytes.clone(), variations: vec![(*b"wght", 700.0)] });
        }
        if axes.contains(b"wdth") {
            styles.push(FontStyle { name: format!("{stem}-SemiCondensed"), bytes: bytes.clone(), variations: vec![(*b"wdth", 87.5)] });
        }
    }
    Ok(styles)
}

/// One glyph as the shaper placed it: its id, the cluster (the text's byte offset it came from) and its pen position
/// and offset in font units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shaped {
    pub glyph: u16,
    pub cluster: u32,
    pub x: i32,
    pub y: i32,
}

/// `text` shaped by rustybuzz: its glyphs and its advance, in font units.
pub fn shape(face: &rustybuzz::Face, text: &str) -> (Vec<Shaped>, i32) {
    let mut buf = rustybuzz::UnicodeBuffer::new();
    buf.push_str(text);
    buf.guess_segment_properties();
    let out = rustybuzz::shape(face, &[], buf);
    let mut x = 0i32;
    let mut g = Vec::with_capacity(out.len());
    for (i, p) in out.glyph_infos().iter().zip(out.glyph_positions()) {
        g.push(Shaped { glyph: i.glyph_id as u16, cluster: i.cluster, x: x + p.x_offset, y: p.y_offset });
        x += p.x_advance;
    }
    (g, x)
}

// ---------------------------------------------------------------------------------------------------------------------
// the corpus
// ---------------------------------------------------------------------------------------------------------------------

/// Text cleaned for drawing: control characters, zero-width spaces and BOMs out, white space as single spaces (the
/// zero-width joiner and non-joiner stay: they choose conjunct forms).
pub fn clean(s: &str) -> String {
    let kept: String = s.chars().map(|c| if c.is_whitespace() { ' ' } else { c })
        .filter(|c| !(c.is_control() || matches!(*c, '\u{200B}' | '\u{FEFF}' | '\u{00AD}' | '\u{2060}' | '\u{200E}' | '\u{200F}'))).collect();
    kept.split(' ').filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

/// The corpus's paragraphs in `lang`'s script: a plain text file's lines, or a JSONL file's messages (a row whose
/// `meta.language` or `lang` names another language is left out), each split at its line breaks.
pub fn read_corpus(paths: &[PathBuf], lang: Lang) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut push = |text: &str, out: &mut Vec<String>| {
        for p in text.split('\n') {
            let c = clean(p);
            if lang.is_its_text(&c) && seen.insert(c.clone()) {
                out.push(c);
            }
        }
    };
    for p in paths {
        let text = std::fs::read_to_string(p).with_context(|| format!("the corpus {}", p.display()))?;
        if p.extension().is_some_and(|e| e == "jsonl" || e == "json") {
            for line in text.lines().filter(|l| !l.trim().is_empty()) {
                let Ok(v) = serde_json::from_str::<Value>(line) else { continue };
                let named = v["meta"]["language"].as_str().or(v["lang"].as_str()).or(v["language"].as_str());
                if let Some(n) = named {
                    if n != lang.code() && !lang.iso3().contains(&n) {
                        continue;
                    }
                }
                if let Some(ms) = v["messages"].as_array() {
                    for m in ms {
                        if let Some(c) = m["content"].as_str() {
                            push(c, &mut out);
                        }
                    }
                }
                for k in ["text", "content"] {
                    if let Some(c) = v[k].as_str() {
                        push(c, &mut out);
                    }
                }
            }
        } else {
            push(&text, &mut out);
        }
    }
    if out.is_empty() {
        bail!("no {} text in the corpus ({} files)", lang.script(), paths.len());
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------------------------------
// a page
// ---------------------------------------------------------------------------------------------------------------------

/// SplitMix64: a page's own numbers.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// [0, 1)
    pub fn f(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
    /// [a, b]
    pub fn int(&mut self, a: usize, b: usize) -> usize {
        a + (self.next_u64() % (b - a + 1) as u64) as usize
    }
    pub fn chance(&mut self, p: f32) -> bool {
        self.f() < p
    }
    /// about N(0, 1) (the sum of four uniforms)
    pub fn normal(&mut self) -> f32 {
        (self.f() + self.f() + self.f() + self.f() - 2.0) * 1.732
    }
}

/// A page's look, drawn from its seed.
#[derive(Debug, Clone, PartialEq)]
pub struct PageStyle {
    pub font: usize,
    /// the em in pixels
    pub px: f32,
    /// the line pitch over the font's own line height (ascender - descender + line gap)
    pub spacing: f32,
    pub lines: usize,
    /// the width the lines wrap to
    pub wrap_width: f32,
    pub margin_x: f32,
    pub margin_y: f32,
    pub centred: bool,
    pub paper: [f32; 3],
    pub ink: [f32; 3],
    /// a brightness slope across the paper (+- this at the corners)
    pub shade: f32,
    pub noise: f32,
    pub degrees: f32,
    /// a Gaussian blur's sigma in pixels (0: none)
    pub blur: f32,
}

impl PageStyle {
    pub fn draw(rng: &mut Rng, fonts: usize) -> Self {
        let px = rng.int(18, 40) as f32;
        let lines = rng.int(3, 15);
        let paper = if rng.chance(0.8) {
            let base = rng.range(218.0, 252.0);
            [base + rng.range(-4.0, 3.0), base + rng.range(-4.0, 2.0), base + rng.range(-12.0, 0.0)]
        } else {
            let base = rng.range(185.0, 220.0);
            [base, base + rng.range(-5.0, 5.0), base + rng.range(-10.0, 5.0)]
        };
        let ink = match rng.int(0, 5) {
            0 => [rng.range(10.0, 40.0), rng.range(20.0, 50.0), rng.range(80.0, 130.0)], // blue-black
            1 => [rng.range(50.0, 80.0), rng.range(30.0, 50.0), rng.range(20.0, 40.0)],  // brown
            _ => { let k = rng.range(0.0, 55.0); [k, k, k] }
        };
        PageStyle {
            font: rng.int(0, fonts - 1),
            px,
            spacing: rng.range(1.0, 1.45),
            lines,
            wrap_width: rng.range(px * 12.0, px * 26.0).clamp(320.0, 1000.0),
            margin_x: rng.range(10.0, 48.0),
            margin_y: rng.range(10.0, 40.0),
            centred: rng.chance(0.12),
            paper,
            ink,
            shade: if rng.chance(0.5) { rng.range(0.0, 14.0) } else { 0.0 },
            noise: rng.range(0.0, 9.0),
            degrees: if rng.chance(0.7) { rng.range(-2.5, 2.5) } else { 0.0 },
            blur: if rng.chance(0.5) { rng.range(0.3, 1.0) } else { 0.0 },
        }
    }
}

/// A line laid out: its text, its glyphs in pixels (id, x, y of the pen on the canvas) and its ink's bounds.
#[derive(Debug, Clone)]
pub struct LaidLine {
    pub text: String,
    pub glyphs: Vec<(u16, f32, f32)>,
    /// [x0, y0, x1, y1] on the unrotated canvas
    pub ink: [f32; 4],
}

/// A rendered page.
pub struct Page {
    pub image: image::RgbImage,
    pub style: PageStyle,
    pub lines: Vec<LaidLine>,
    /// each line's ink box on the final picture (the rotated box's bounds), [x0, y0, x1, y1]
    pub boxes: Vec<[f32; 4]>,
}

impl Page {
    /// The row's answer: the lines drawn, in order.
    pub fn text(&self) -> String {
        self.lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join("\n")
    }
}

/// The glyph's scale for ab_glyph so its em is `px` (ab_glyph's scale is the font's ascent-to-descent height).
fn glyph_scale(font: &ab_glyph::FontRef, px: f32) -> f32 {
    px * font.height_unscaled() / font.units_per_em().unwrap_or(1000.0)
}

/// Ink bounds of shaped glyphs placed with the pen at (x0, base); None when nothing has an outline.
fn ink_bounds(font: &ab_glyph::FontRef, scale: f32, glyphs: &[(u16, f32, f32)]) -> Option<[f32; 4]> {
    let mut b: Option<[f32; 4]> = None;
    for &(id, x, y) in glyphs {
        if let Some(o) = font.outline_glyph(ab_glyph::GlyphId(id).with_scale_and_position(scale, ab_glyph::point(x, y))) {
            let r = o.px_bounds();
            b = Some(match b {
                None => [r.min.x, r.min.y, r.max.x, r.max.y],
                Some(c) => [c[0].min(r.min.x), c[1].min(r.min.y), c[2].max(r.max.x), c[3].max(r.max.y)],
            });
        }
    }
    b
}

/// Lay out and draw one page from `paras` (starting at a paragraph and word the page's numbers choose).
pub fn render_page(styles: &[FontStyle], paras: &[String], rng: &mut Rng) -> Result<Page> {
    let st = PageStyle::draw(rng, styles.len());
    let style = &styles[st.font];
    let face = style.face()?;
    let font = style.font()?;
    let upem = face.units_per_em() as f32;
    let k = st.px / upem;
    let scale = glyph_scale(&font, st.px);
    let line_h = (face.ascender() as f32 - face.descender() as f32 + face.line_gap() as f32) * k;
    let pitch = line_h * st.spacing;
    let has_all = |text: &str| -> bool { shape(&face, text).0.iter().all(|g| g.glyph != 0) };
    // wrap words into lines no wider (in advance and in ink) than the wrap width
    let fits = |text: &str| -> Option<(Vec<(u16, f32, f32)>, f32)> {
        let (g, adv) = shape(&face, text);
        let placed: Vec<(u16, f32, f32)> = g.iter().map(|s| (s.glyph, s.x as f32 * k, -(s.y as f32) * k)).collect();
        let ink = ink_bounds(&font, scale, &placed)?;
        let w = (adv as f32 * k).max(ink[2]) - ink[0].min(0.0);
        (w <= st.wrap_width).then_some((placed, adv as f32 * k))
    };
    let mut lines: Vec<(String, Vec<(u16, f32, f32)>, f32)> = Vec::new();
    let mut p = rng.int(0, paras.len() - 1);
    let mut first = true;
    let mut tries = 0;
    while lines.len() < st.lines && tries < paras.len().min(4000) {
        tries += 1;
        let para = &paras[p % paras.len()];
        p += 1;
        if !has_all(para) {
            continue;
        }
        let mut words: Vec<&str> = para.split(' ').collect();
        if first {
            // start inside the first paragraph at a word
            let skip = rng.int(0, words.len().saturating_sub(1) * 2 / 3);
            words.drain(..skip);
            first = false;
        }
        let mut cur: Option<(String, Vec<(u16, f32, f32)>, f32)> = None;
        for w in words {
            if lines.len() >= st.lines {
                break;
            }
            let cand = match &cur {
                Some((t, _, _)) => format!("{t} {w}"),
                None => w.to_string(),
            };
            match fits(&cand) {
                Some((g, adv)) => cur = Some((cand, g, adv)),
                None => {
                    if let Some(c) = cur.take() {
                        lines.push(c);
                        if lines.len() >= st.lines {
                            break;
                        }
                    }
                    // a word too wide for a line of its own is left out
                    cur = fits(w).map(|(g, adv)| (w.to_string(), g, adv));
                }
            }
        }
        if let Some(c) = cur.take() {
            if lines.len() < st.lines {
                lines.push(c);
            }
        }
    }
    if lines.len() < 3.min(st.lines) {
        bail!("the corpus gave only {} lines for a page", lines.len());
    }
    // place the lines: baselines a pitch apart; the canvas is the ink's bounds plus the margins
    let asc = face.ascender() as f32 * k;
    let mut laid: Vec<LaidLine> = Vec::new();
    for (i, (text, g, adv)) in lines.into_iter().enumerate() {
        let dx = if st.centred { (st.wrap_width - adv) / 2.0 } else { 0.0 };
        let base = asc + i as f32 * pitch;
        let glyphs: Vec<(u16, f32, f32)> = g.iter().map(|&(id, x, y)| (id, x + dx, y + base)).collect();
        let ink = ink_bounds(&font, scale, &glyphs).ok_or_else(|| anyhow!("a line without ink"))?;
        laid.push(LaidLine { text, glyphs, ink });
    }
    let (x0, y0) = laid.iter().fold((f32::MAX, f32::MAX), |(a, b), l| (a.min(l.ink[0]), b.min(l.ink[1])));
    let (x1, y1) = laid.iter().fold((f32::MIN, f32::MIN), |(a, b), l| (a.max(l.ink[2]), b.max(l.ink[3])));
    let left = x0.min(0.0);
    let (tx, ty) = (st.margin_x - left, st.margin_y - y0);
    let w = (x1.max(st.wrap_width) - left + 2.0 * st.margin_x).ceil() as usize;
    let h = ((y1 - y0) + 2.0 * st.margin_y).ceil() as usize;
    for l in &mut laid {
        for g in &mut l.glyphs {
            g.1 += tx;
            g.2 += ty;
        }
        l.ink = [l.ink[0] + tx, l.ink[1] + ty, l.ink[2] + tx, l.ink[3] + ty];
    }
    // coverage
    let mut cov = vec![0f32; w * h];
    for l in &laid {
        for &(id, x, y) in &l.glyphs {
            if let Some(o) = font.outline_glyph(ab_glyph::GlyphId(id).with_scale_and_position(scale, ab_glyph::point(x, y))) {
                let b = o.px_bounds();
                o.draw(|gx, gy, c| {
                    let (px, py) = (b.min.x as i64 + gx as i64, b.min.y as i64 + gy as i64);
                    if px >= 0 && py >= 0 && (px as usize) < w && (py as usize) < h {
                        let v = &mut cov[py as usize * w + px as usize];
                        *v = (*v + c).min(1.0);
                    } else if c > 0.0 {
                        // the canvas is made from the ink's bounds: nothing falls outside
                        debug_assert!(false, "ink outside the canvas");
                    }
                });
            }
        }
    }
    // rotation: a canvas that holds the turned page
    let (cw, ch, cov, boxes) = if st.degrees != 0.0 {
        let t = st.degrees.to_radians();
        let (s, c) = (t.sin(), t.cos());
        let nw = (w as f32 * c.abs() + h as f32 * s.abs()).ceil() as usize + 2;
        let nh = (w as f32 * s.abs() + h as f32 * c.abs()).ceil() as usize + 2;
        let (cx, cy, ncx, ncy) = (w as f32 / 2.0, h as f32 / 2.0, nw as f32 / 2.0, nh as f32 / 2.0);
        let mut out = vec![0f32; nw * nh];
        for y in 0..nh {
            for x in 0..nw {
                // the source point of this pixel's centre (the inverse rotation)
                let (dx, dy) = (x as f32 + 0.5 - ncx, y as f32 + 0.5 - ncy);
                let sx = c * dx + s * dy + cx - 0.5;
                let sy = -s * dx + c * dy + cy - 0.5;
                let (fx, fy) = (sx.floor(), sy.floor());
                let (ax, ay) = (sx - fx, sy - fy);
                let at = |xx: f32, yy: f32| -> f32 {
                    if xx < 0.0 || yy < 0.0 || xx >= w as f32 || yy >= h as f32 { 0.0 } else { cov[yy as usize * w + xx as usize] }
                };
                out[y * nw + x] = at(fx, fy) * (1.0 - ax) * (1.0 - ay) + at(fx + 1.0, fy) * ax * (1.0 - ay) + at(fx, fy + 1.0) * (1.0 - ax) * ay
                    + at(fx + 1.0, fy + 1.0) * ax * ay;
            }
        }
        let fwd = |x: f32, y: f32| -> (f32, f32) { let (dx, dy) = (x - cx, y - cy); (c * dx - s * dy + ncx, s * dx + c * dy + ncy) };
        let boxes = laid.iter().map(|l| {
            let pts = [fwd(l.ink[0], l.ink[1]), fwd(l.ink[2], l.ink[1]), fwd(l.ink[0], l.ink[3]), fwd(l.ink[2], l.ink[3])];
            let (mut b0, mut b1, mut b2, mut b3) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            for (x, y) in pts {
                b0 = b0.min(x);
                b1 = b1.min(y);
                b2 = b2.max(x);
                b3 = b3.max(y);
            }
            [b0, b1, b2, b3]
        }).collect();
        (nw, nh, out, boxes)
    } else {
        (w, h, cov, laid.iter().map(|l| l.ink).collect())
    };
    // blur the coverage (the print's edge), then paper, shade and noise
    let cov = if st.blur > 0.0 { gaussian_blur(&cov, cw, ch, st.blur) } else { cov };
    let mut img = image::RgbImage::new(cw as u32, ch as u32);
    let (gx, gy) = (rng.range(-1.0, 1.0), rng.range(-1.0, 1.0));
    for y in 0..ch {
        for x in 0..cw {
            let a = cov[y * cw + x];
            let shade = st.shade * (gx * (x as f32 / cw as f32 - 0.5) + gy * (y as f32 / ch as f32 - 0.5)) * 2.0;
            let n = st.noise * rng.normal();
            let mut px = [0u8; 3];
            for i in 0..3 {
                let v = (st.paper[i] + shade) * (1.0 - a) + st.ink[i] * a + n;
                px[i] = v.round().clamp(0.0, 255.0) as u8;
            }
            img.put_pixel(x as u32, y as u32, image::Rgb(px));
        }
    }
    Ok(Page { image: img, style: st, lines: laid, boxes })
}

/// A separable Gaussian blur of a coverage map (edges clamped).
fn gaussian_blur(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let r = (sigma * 3.0).ceil() as i64;
    let k: Vec<f32> = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let sum: f32 = k.iter().sum();
    let k: Vec<f32> = k.iter().map(|v| v / sum).collect();
    let mut tmp = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut a = 0.0;
            for (j, kv) in k.iter().enumerate() {
                let xx = (x as i64 + j as i64 - r).clamp(0, w as i64 - 1) as usize;
                a += kv * src[y * w + xx];
            }
            tmp[y * w + x] = a;
        }
    }
    let mut out = vec![0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut a = 0.0;
            for (j, kv) in k.iter().enumerate() {
                let yy = (y as i64 + j as i64 - r).clamp(0, h as i64 - 1) as usize;
                a += kv * tmp[yy * w + x];
            }
            out[y * w + x] = a;
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// a set
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub fonts: PathBuf,
    pub corpus: Vec<PathBuf>,
    pub lang: Lang,
    pub count: usize,
    pub out: PathBuf,
    pub seed: u64,
    pub threads: usize,
}

impl Default for RenderOptions {
    fn default() -> Self {
        RenderOptions { fonts: PathBuf::new(), corpus: Vec::new(), lang: Lang::Hi, count: 0, out: PathBuf::new(), seed: 1, threads: 4 }
    }
}

/// What a set took.
#[derive(Debug, Clone)]
pub struct RenderReport {
    pub jsonl: PathBuf,
    pub pages: usize,
    pub lines: usize,
    pub chars: usize,
    pub bytes: u64,
    pub seconds: f64,
    pub fonts: Vec<String>,
    pub paragraphs: usize,
}

impl RenderReport {
    pub fn to_json(&self) -> Value {
        json!({"pages": self.pages, "lines": self.lines, "characters": self.chars, "bytes": self.bytes, "seconds": self.seconds, "fonts": self.fonts,
               "corpus_paragraphs": self.paragraphs})
    }
}

/// Page `i`'s own seed.
pub fn page_seed(seed: u64, lang: Lang, i: usize) -> u64 {
    let mut r = Rng::new(seed ^ ((lang as u64 + 1) << 56) ^ (i as u64).wrapping_mul(0xA24B_AED4_963E_E407));
    r.next_u64()
}

/// The page's file name, relative to the output folder.
pub fn page_name(lang: Lang, i: usize) -> String {
    format!("{0}/{0}-{i:06}.png", lang.code())
}

/// The Drishti row of a page.
pub fn page_row(lang: Lang, image: &str, text: &str) -> Value {
    json!({"messages": [{"role": "user", "content": PROMPT}, {"role": "assistant", "content": text}], "images": [image],
           "source": format!("render-{}", lang.code()), "lang": lang.code()})
}

/// Render `count` pages (see the module's notes).
pub fn render_pages(o: &RenderOptions, on_log: &mut (dyn FnMut(String) + Send)) -> Result<RenderReport> {
    let t0 = std::time::Instant::now();
    let styles = load_styles(&o.fonts, o.lang)?;
    let paras = read_corpus(&o.corpus, o.lang)?;
    on_log(format!("{} font styles ({}), {} paragraphs of {} text", styles.len(), styles.iter().map(|s| s.name.as_str()).collect::<Vec<_>>().join(", "),
                   paras.len(), o.lang.script()));
    let dir = o.out.join(o.lang.code());
    std::fs::create_dir_all(&dir).with_context(|| format!("{}", dir.display()))?;
    let threads = o.threads.clamp(1, 64);
    let done = std::sync::atomic::AtomicUsize::new(0);
    let log = std::sync::Mutex::new(on_log);
    let results: Vec<Result<Vec<(usize, String, usize, u64)>>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads).map(|t| {
            let (styles, paras, done, log) = (&styles, &paras, &done, &log);
            sc.spawn(move || -> Result<Vec<(usize, String, usize, u64)>> {
                let mut rows = Vec::new();
                for i in (t..o.count).step_by(threads) {
                    let mut rng = Rng::new(page_seed(o.seed, o.lang, i));
                    let page = render_page(styles, paras, &mut rng).with_context(|| format!("page {i}"))?;
                    let name = page_name(o.lang, i);
                    let path = o.out.join(&name);
                    page.image.save(&path).with_context(|| format!("{}", path.display()))?;
                    let bytes = std::fs::metadata(&path)?.len();
                    rows.push((i, page.text(), page.lines.len(), bytes));
                    let n = done.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
                    if n % 100 == 0 || n == o.count {
                        let el = t0.elapsed().as_secs_f64();
                        (log.lock().unwrap())(format!("{n} of {} pages ({:.1} a second)", o.count, n as f64 / el.max(1e-9)));
                    }
                }
                Ok(rows)
            })
        }).collect();
        hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow!("a render thread panicked")))).collect()
    });
    let mut rows = Vec::with_capacity(o.count);
    for r in results {
        rows.extend(r?);
    }
    rows.sort_by_key(|r| r.0);
    let jsonl = o.out.join(format!("{}.jsonl", o.lang.code()));
    let mut text = String::new();
    let (mut lines, mut chars, mut bytes) = (0, 0, 0u64);
    for (i, t, n, b) in &rows {
        text.push_str(&page_row(o.lang, &page_name(o.lang, *i), t).to_string());
        text.push('\n');
        lines += n;
        chars += t.chars().count();
        bytes += b;
    }
    std::fs::write(&jsonl, &text)?;
    bytes += text.len() as u64;
    Ok(RenderReport { jsonl, pages: rows.len(), lines, chars, bytes, seconds: t0.elapsed().as_secs_f64(), fonts: styles.iter().map(|s| s.name.clone()).collect(),
                      paragraphs: paras.len() })
}
