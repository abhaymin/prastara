//! Drishti's synthetic OCR pages: the shaping (conjuncts, reordering), determinism, and rows whose text is exactly
//! what is drawn. The fonts are the Noto Indic fonts the data folder holds (AM2_DRISHTI_FONTS, else
//! ~/Development/Strata-data/workshop/downloads/drishti/fonts-noto); without them the tests say so and pass.

mod common;

use std::path::PathBuf;

use serde_json::json;
use strata_workshop::render_pages::{self, load_styles, read_corpus, render_page, shape, Lang, RenderOptions, Rng};

fn fonts() -> Option<PathBuf> {
    let p = std::env::var_os("AM2_DRISHTI_FONTS").map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join("Development/Strata-data/workshop/downloads/drishti/fonts-noto")))?;
    if p.join("NotoSansDevanagari[wdth,wght].ttf").is_file() {
        Some(p)
    } else {
        eprintln!("no Noto fonts at {}: the render tests are skipped", p.display());
        None
    }
}

/// Text of each script (more than a page needs), with an English line and another language's row the reader leaves out.
fn corpus(dir: &std::path::Path) -> PathBuf {
    let lines = [
        ("hi", "भारत एक विशाल देश है जहाँ अनेक भाषाएँ बोली जाती हैं। क्षेत्रीय संस्कृति और परंपराएँ इसकी पहचान हैं। विद्यार्थी पुस्तकालय में पढ़ते हैं और शिक्षक उन्हें प्रश्नों के उत्तर समझाते हैं।"),
        ("hi", "गंगा नदी के किनारे बसे शहरों में सुबह की आरती देखने के लिए लोग दूर दूर से आते हैं। स्वतंत्रता दिवस पर विद्यालयों में कार्यक्रम होते हैं।"),
        ("hi", "किसान खेतों में गेहूँ और धान उगाते हैं, वर्षा ऋतु में नदियाँ भर जाती हैं और पेड़ों पर नई पत्तियाँ आती हैं। त्योहारों पर घरों में मिठाइयाँ बनती हैं।"),
        ("ta", "தமிழ் மொழி உலகின் பழமையான மொழிகளில் ஒன்றாகும். கோயில்களும் இலக்கியங்களும் அதன் பெருமையைச் சொல்கின்றன. மாணவர்கள் பள்ளியில் கணிதமும் அறிவியலும் கற்கிறார்கள்."),
        ("ta", "சென்னை நகரில் கடற்கரை மிகவும் அழகானது. மாலை நேரத்தில் மக்கள் குடும்பத்துடன் அங்கு செல்கிறார்கள். விவசாயிகள் நெல் பயிரிடுகிறார்கள், மழைக்காலத்தில் ஏரிகள் நிறைகின்றன."),
        ("ta", "நூலகத்தில் பல புத்தகங்கள் உள்ளன. குழந்தைகள் கதைகளைப் படித்து மகிழ்கிறார்கள். ஆசிரியர் பாடங்களை எளிமையாக விளக்குகிறார், மாணவர்கள் கேள்விகள் கேட்கிறார்கள்."),
        ("ml", "തിരുവനന്തപുരം കേരളത്തിന്റെ തലസ്ഥാനമാണ്. മഴക്കാലത്ത് നദികൾ നിറഞ്ഞൊഴുകുന്നു. കുട്ടികൾ സ്കൂളിൽ പോയി പാഠങ്ങൾ പഠിക്കുന്നു, അധ്യാപകർ ചോദ്യങ്ങൾക്ക് ഉത്തരം നൽകുന്നു."),
        ("ml", "ഓണം കേരളത്തിലെ പ്രധാന ഉത്സവമാണ്. പൂക്കളവും സദ്യയും വള്ളംകളിയും ഓണത്തിന്റെ ഭാഗമാണ്. ഗ്രാമങ്ങളിൽ ജനങ്ങൾ ഒരുമിച്ച് ആഘോഷിക്കുന്നു."),
        ("ml", "കേരളം പ്രകൃതി ഭംഗി നിറഞ്ഞ സംസ്ഥാനമാണ്. കായലുകളും തെങ്ങുകളും നിറഞ്ഞ ഗ്രാമങ്ങളിൽ ജനങ്ങൾ സന്തോഷത്തോടെ ജീവിക്കുന്നു. വിദ്യാഭ്യാസത്തിൽ സംസ്ഥാനം മുന്നിലാണ്."),
    ];
    let mut rows: Vec<serde_json::Value> = lines.iter().map(|(l, t)| json!({"messages": [{"role": "user", "content": format!("Here is the start of a {l} news passage. Write what comes next, in {l}:\n\n{t}")},
        {"role": "assistant", "content": *t}], "meta": {"language": l}})).collect();
    rows.push(json!({"messages": [{"role": "user", "content": "मराठी भाषेतील हा परिच्छेद येथे वगळला जावा कारण भाषा वेगळी आहे आणि नियम तसाच आहे."}], "meta": {"language": "mar"}}));
    let p = dir.join("corpus.jsonl");
    common::write_jsonl(&p, &rows);
    p
}

/// Devanagari क्ष (KA, VIRAMA, SSA) shapes to one conjunct glyph in one cluster; कि's vowel sign is drawn before the
/// consonant it follows in the text (reordered), both in the one cluster; each script's KA + VIRAMA + SSA is one
/// cluster with fewer glyphs than code points (a conjunct; in Gurmukhi, which has none for SSA, KA + VIRAMA + RA's
/// subjoined RA), and no glyph is missing.
#[test]
fn conjuncts_and_reordering_are_shaped() {
    let Some(f) = fonts() else { return };
    let styles = load_styles(&f, Lang::Hi).unwrap();
    let sans = styles.iter().find(|s| s.name == "NotoSansDevanagari-Regular").unwrap();
    let face = sans.face().unwrap();
    let (g, _) = shape(&face, "क्ष");
    eprintln!("क्ष: {g:?}");
    assert_eq!(g.len(), 1, "क्ष is one glyph: {g:?}");
    assert_eq!(g[0].cluster, 0);
    assert_ne!(g[0].glyph, 0);
    assert_ne!(Some(g[0].glyph as u16), face.glyph_index('क').map(|x| x.0), "a conjunct glyph, not KA");
    let (ki, _) = shape(&face, "कि");
    assert_eq!(ki.len(), 2);
    assert!(ki.iter().all(|x| x.cluster == 0), "{ki:?}");
    assert_eq!(Some(ki[1].glyph), face.glyph_index('क').map(|x| x.0), "the i-matra is drawn first, KA second: {ki:?}");
    // the bold and the serif shape it the same way (their own glyphs)
    for s in &styles {
        let (g, _) = shape(&s.face().unwrap(), "क्ष");
        assert_eq!(g.len(), 1, "{}: {g:?}", s.name);
    }
    for (lang, text) in [(Lang::Bn, "ক্ষ"), (Lang::Ta, "க்ஷ"), (Lang::Te, "క్ష"), (Lang::Ml, "ക്ഷ"), (Lang::Kn, "ಕ್ಷ"), (Lang::Gu, "ક્ષ"), (Lang::Pa, "ਕ੍ਰ"),
                         (Lang::Or, "କ୍ଷ")] {
        for s in load_styles(&f, lang).unwrap() {
            let (g, _) = shape(&s.face().unwrap(), text);
            eprintln!("{} {text}: {} glyphs, clusters {:?}", s.name, g.len(), g.iter().map(|x| x.cluster).collect::<Vec<_>>());
            assert!(g.iter().all(|x| x.glyph != 0), "{}: a missing glyph", s.name);
            assert!(g.iter().all(|x| x.cluster == 0), "{} {text}: one cluster: {g:?}", s.name);
            assert!(g.len() < text.chars().count(), "{} {text}: {} glyphs for {} code points", s.name, g.len(), text.chars().count());
        }
    }
}

/// The corpus reader keeps the script's paragraphs (not the English prompt, not another language's rows).
#[test]
fn the_corpus_keeps_the_scripts_text() {
    let root = common::temp_dir("render-corpus");
    let c = corpus(&root);
    let hi = read_corpus(std::slice::from_ref(&c), Lang::Hi).unwrap();
    assert_eq!(hi.len(), 3, "{hi:?}");
    assert!(hi.iter().all(|p| !p.contains("news passage") && !p.contains("मराठी")));
    let mr = read_corpus(std::slice::from_ref(&c), Lang::Mr).unwrap();
    assert_eq!(mr.len(), 1);
    assert!(read_corpus(std::slice::from_ref(&c), Lang::Te).is_err(), "no Telugu text");
    assert_eq!(render_pages::clean(" a\u{200B}b \t c\u{200C}d "), "ab c\u{200C}d");
}

/// The same seed gives the same pages and rows whatever the threads; another seed gives others.
#[test]
fn pages_are_the_same_for_a_seed() {
    let Some(f) = fonts() else { return };
    let root = common::temp_dir("render-seed");
    let c = corpus(&root);
    let run = |name: &str, seed: u64, threads: usize| -> (Vec<Vec<u8>>, String) {
        let o = RenderOptions { fonts: f.clone(), corpus: vec![c.clone()], lang: Lang::Hi, count: 6, out: root.join(name), seed, threads };
        let r = render_pages::render_pages(&o, &mut |l| eprintln!("{l}")).unwrap();
        assert_eq!(r.pages, 6);
        let pngs = (0..6).map(|i| std::fs::read(o.out.join(render_pages::page_name(Lang::Hi, i))).unwrap()).collect();
        (pngs, std::fs::read_to_string(&r.jsonl).unwrap())
    };
    let a = run("a", 3, 1);
    let b = run("b", 3, 3);
    assert_eq!(a.1, b.1, "the rows");
    assert!(a.0 == b.0, "the pictures, byte for byte");
    let c2 = run("c", 4, 2);
    assert_ne!(a.1, c2.1);
    assert!(a.0.iter().zip(&c2.0).all(|(x, y)| x != y));
    // the row format
    let row: serde_json::Value = serde_json::from_str(a.1.lines().next().unwrap()).unwrap();
    assert_eq!(row["messages"][0], json!({"role": "user", "content": "<image>\nRead the text in this picture."}));
    assert_eq!((row["source"].as_str(), row["lang"].as_str(), row["images"][0].as_str()), (Some("render-hi"), Some("hi"), Some("hi/hi-000000.png")));
    assert_eq!(row.as_object().unwrap().len(), 4);
}

/// Each page's answer is exactly the lines drawn: the label's lines shaped again give the glyphs that were drawn (none
/// missing), every line's ink is inside the picture, each line's box has ink, and there is no ink outside the boxes.
#[test]
fn the_text_is_what_is_drawn() {
    let Some(f) = fonts() else { return };
    let root = common::temp_dir("render-text");
    let c = corpus(&root);
    for lang in [Lang::Hi, Lang::Ta, Lang::Ml] {
        let styles = load_styles(&f, lang).unwrap();
        let paras = read_corpus(std::slice::from_ref(&c), lang).unwrap();
        let (mut rotated, mut lines) = (0, 0);
        for i in 0..12 {
            let mut rng = Rng::new(render_pages::page_seed(9, lang, i));
            let page = render_page(&styles, &paras, &mut rng).unwrap();
            let text = page.text();
            let label: Vec<&str> = text.split('\n').collect();
            assert!((3..=15).contains(&label.len()) || label.len() == page.style.lines, "{} lines", label.len());
            assert_eq!(label.len(), page.lines.len());
            let face = styles[page.style.font].face().unwrap();
            let (w, h) = (page.image.width() as f32, page.image.height() as f32);
            for (l, (laid, bx)) in label.iter().zip(page.lines.iter().zip(&page.boxes)) {
                assert_eq!(*l, laid.text);
                assert!(!l.starts_with(' ') && !l.ends_with(' ') && !l.contains("  "));
                let (g, _) = shape(&face, l);
                assert_eq!(g.iter().map(|x| x.glyph).collect::<Vec<_>>(), laid.glyphs.iter().map(|x| x.0).collect::<Vec<_>>(), "{l}");
                assert!(g.iter().all(|x| x.glyph != 0), "a glyph missing in {l}");
                assert!(bx[0] >= 0.0 && bx[1] >= 0.0 && bx[2] <= w && bx[3] <= h, "line {l:?} at {bx:?} in {w} x {h}");
            }
            // the pixels: ink only in the lines' boxes (a blur's reach around them), some in each
            let lum = |p: [f32; 3]| 0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2];
            let (paper, ink) = (lum(page.style.paper), lum(page.style.ink));
            let dark = paper - 0.6 * (paper - ink);
            let pad = 3.0 + 3.0 * page.style.blur;
            let mut per_line = vec![0usize; page.boxes.len()];
            for (x, y, p) in page.image.enumerate_pixels() {
                if lum([p[0] as f32, p[1] as f32, p[2] as f32]) >= dark {
                    continue;
                }
                let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
                let mut inside = false;
                for (k, b) in page.boxes.iter().enumerate() {
                    if fx >= b[0] - pad && fx <= b[2] + pad && fy >= b[1] - pad && fy <= b[3] + pad {
                        inside = true;
                        per_line[k] += 1;
                    }
                }
                assert!(inside, "ink at {x},{y} outside every line ({:?})", page.style);
            }
            assert!(per_line.iter().all(|n| *n > 20), "every line has ink: {per_line:?}");
            rotated += (page.style.degrees != 0.0) as usize;
            lines += page.lines.len();
        }
        eprintln!("{}: 12 pages, {lines} lines, {rotated} rotated", lang.code());
        assert!(rotated > 0);
    }
}

/// render-pages from the command line.
#[test]
fn render_pages_command() {
    let Some(f) = fonts() else { return };
    let root = common::temp_dir("render-cli");
    let c = corpus(&root);
    let out = root.join("set");
    let o = std::process::Command::new(env!("CARGO_BIN_EXE_am2strata-workshop")).args(["--json", "render-pages", "--fonts"]).arg(&f).arg("--corpus").arg(&c)
        .args(["--lang", "ta", "--count", "3", "--out"]).arg(&out).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stdout));
    let ev: Vec<serde_json::Value> = String::from_utf8_lossy(&o.stdout).lines().map(|l| serde_json::from_str(l).unwrap()).collect();
    let done = ev.iter().find(|e| e["event"] == "done").unwrap();
    assert_eq!(done["pages"].as_u64(), Some(3));
    let rows = std::fs::read_to_string(out.join("ta.jsonl")).unwrap();
    assert_eq!(rows.lines().count(), 3);
    for r in rows.lines() {
        let v: serde_json::Value = serde_json::from_str(r).unwrap();
        let img = out.join(v["images"][0].as_str().unwrap());
        assert!(image::open(&img).is_ok(), "{}", img.display());
        assert!(v["messages"][1]["content"].as_str().unwrap().chars().any(|ch| ('\u{0B80}'..='\u{0BFF}').contains(&ch)));
    }
}
