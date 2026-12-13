//! Cinematic direction for image and video requests (owner, 2026-12-13).
//!
//! A request may carry an optional `"direction"` block instead of hand-written prompt wording:
//! ```json
//! "direction": {
//!   "series": "moon-woman",
//!   "camera": {"body": "alexa35", "lens_mm": 85, "aperture": 2.0, "grain": "subtle"},
//!   "light": {"key": "hard cool rim from behind", "fill": "warm bounce from below", "falloff": "soft"},
//!   "skin": "natural",      // natural | stylized | none
//!   "cloth": "physical",    // physical | static
//!   "motion": {"camera": "slow push-in", "secondary": ["hair", "hem"]}
//! }
//! ```
//! The server expands it into wording for the model family (Qwen-Image, Z-Image, Wan each respond to different
//! phrasing) plus a negative prompt, and enforces the guard rail: realistic skin on a person only for an approved
//! series.

use serde_json::Value;

/// Series the owner approved for realistic people (2026-12-03: "moon-woman" only).
pub const REALISTIC_SERIES: &[&str] = &["moon-woman"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    QwenImage,
    ZImage,
    Wan,
    Other,
}

impl Family {
    pub fn of(model: &str) -> Family {
        let m = model.to_ascii_lowercase();
        if m.contains("qwen-image") {
            Family::QwenImage
        } else if m.contains("z-image") {
            Family::ZImage
        } else if m.contains("wan") {
            Family::Wan
        } else {
            Family::Other
        }
    }
    fn video(self) -> bool {
        self == Family::Wan
    }
    /// Z-Image Turbo is guidance-distilled: a negative prompt does nothing, so the "avoid" wording goes positive.
    fn reads_negative(self) -> bool {
        self != Family::ZImage
    }
}

#[derive(Debug, Default, PartialEq)]
pub struct Expanded {
    /// appended to the caller's prompt (and to every scene's prompt)
    pub positive: String,
    /// merged into the negative prompt; empty for a family that ignores one
    pub negative: String,
    /// the block as understood, for the job record and the planner's "shown before generating"
    pub summary: String,
}

fn s<'a>(v: &'a Value, k: &str) -> Option<&'a str> {
    v.get(k).and_then(Value::as_str).map(str::trim).filter(|x| !x.is_empty())
}

fn camera_body(b: &str) -> String {
    match b.to_ascii_lowercase().replace([' ', '-', '_'], "").as_str() {
        "alexa35" => "ARRI Alexa 35".into(),
        "alexamini" | "alexaminilf" => "ARRI Alexa Mini LF".into(),
        "venice" | "venice2" => "Sony Venice 2".into(),
        "red" | "v-raptor" | "vraptor" => "RED V-Raptor".into(),
        "35mm" | "film" | "portra" => "35mm film, Kodak Portra".into(),
        _ => b.to_string(),
    }
}

/// Parse and expand a direction block. `Ok(None)`: the request has none. `Err`: refused, with the rule named.
pub fn expand(req: &Value, model: &str) -> Result<Option<Expanded>, String> {
    let Some(d) = req.get("direction").filter(|d| !d.is_null()) else { return Ok(None) };
    if !d.is_object() {
        return Err("direction must be an object: {camera, light, skin, cloth, motion, series}".into());
    }
    let fam = Family::of(model);
    let skin = s(d, "skin").unwrap_or("none");
    let cloth = s(d, "cloth").unwrap_or("static");
    if !["natural", "stylized", "none"].contains(&skin) {
        return Err(format!("direction.skin: natural, stylized or none, not {skin:?}"));
    }
    if !["physical", "static"].contains(&cloth) {
        return Err(format!("direction.cloth: physical or static, not {cloth:?}"));
    }
    // guard rail: realistic people only in an approved series
    let series = s(d, "series").or_else(|| s(req, "series"));
    if skin == "natural" && !series.is_some_and(|x| REALISTIC_SERIES.contains(&x)) {
        return Err(format!(
            "direction.skin \"natural\" (a realistic person) is allowed only for an approved series ({}); name it in \
             direction.series. Other series stay illustrated or faceless: use skin \"stylized\" or \"none\"",
            REALISTIC_SERIES.join(", ")));
    }

    let mut pos: Vec<String> = Vec::new();
    let mut neg: Vec<&str> = Vec::new();

    // camera
    if let Some(c) = d.get("camera").filter(|c| c.is_object()) {
        let mut cam = Vec::new();
        if let Some(b) = s(c, "body") {
            cam.push(format!("shot on {}", camera_body(b)));
        }
        if let Some(mm) = c.get("lens_mm").and_then(Value::as_f64) {
            cam.push(format!("{}mm lens", mm.round() as i64));
        }
        if let Some(f) = c.get("aperture").and_then(Value::as_f64) {
            cam.push(format!("f/{f}, shallow depth of field"));
        }
        match s(c, "grain") {
            Some("none") | None => {}
            Some(g) => cam.push(format!("{g} film grain")),
        }
        if !cam.is_empty() {
            pos.push(cam.join(", "));
        }
    }
    // light
    if let Some(l) = d.get("light").filter(|l| l.is_object()) {
        let mut li = Vec::new();
        if let Some(k) = s(l, "key") {
            li.push(format!("key light: {k}"));
        }
        if let Some(f) = s(l, "fill") {
            li.push(format!("fill: {f}"));
        }
        if let Some(f) = s(l, "falloff") {
            li.push(format!("{f} light falloff"));
        }
        if !li.is_empty() {
            pos.push(format!("cinematic lighting, {}", li.join(", ")));
        }
    } else if let Some(l) = s(d, "light") {
        pos.push(format!("cinematic lighting, {l}"));
    }
    // skin
    match skin {
        "natural" => {
            pos.push(match fam {
                // Qwen-Image follows long descriptive sentences
                Family::QwenImage => "true-to-life human skin with visible pores, fine vellus hair, subtle freckles and \
                    natural unevenness of tone, natural specular highlights on the nose and cheekbones, unretouched".into(),
                // Z-Image Turbo: short photographic tags, and no negative prompt, so "avoid" goes here
                Family::ZImage => "raw photo, natural skin texture, visible pores, vellus hair, freckles, \
                    unretouched, matte skin, no makeup filter".into(),
                Family::Wan => "realistic skin with pores and natural tone, steady face, consistent identity".into(),
                Family::Other => "natural skin texture with visible pores, unretouched".into(),
            });
            neg.extend(["airbrushed skin", "plastic skin", "waxy skin", "beauty filter", "glossy skin",
                        "smooth doll face", "porcelain skin", "over-retouched", "CGI"]);
        }
        "stylized" => {
            pos.push("illustrated, painterly, stylized figures".into());
            neg.extend(["photorealistic person", "photograph of a real person"]);
        }
        _ => {}
    }
    // cloth
    if cloth == "physical" {
        if fam.video() {
            pos.push("fabric with real weight, folds and creases; hair, hem and sleeves keep moving on their own \
                      with gentle secondary motion behind the main action".into());
            neg.extend(["stiff fabric", "frozen cloth", "clothing clipping"]);
        } else {
            pos.push(match fam {
                Family::ZImage => "heavy fabric, deep folds, creases, fabric catching the light".into(),
                _ => "the fabric has real weight: deep folds, creases where it bends, and a soft sheen where it catches \
                      the light".into(),
            });
            neg.extend(["stiff weightless fabric", "plastic-looking clothes"]);
        }
    }
    // motion: video only; a still ignores it rather than drawing motion blur
    if fam.video() {
        if let Some(m) = d.get("motion").filter(|m| m.is_object()) {
            if let Some(c) = s(m, "camera") {
                pos.push(format!("camera: {c}, slow and smooth"));
            }
            if let Some(sec) = m.get("secondary").and_then(Value::as_array) {
                let parts: Vec<&str> = sec.iter().filter_map(Value::as_str).collect();
                if !parts.is_empty() {
                    pos.push(format!("{} drift softly", parts.join(" and ")));
                }
            }
            neg.extend(["jerky camera", "fast cuts", "warping", "morphing face"]);
        }
    }

    let negative = if fam.reads_negative() { neg.join(", ") } else { String::new() };
    let summary = format!("skin {skin}, cloth {cloth}{}{}",
                          series.map(|x| format!(", series {x}")).unwrap_or_default(),
                          if fam == Family::Other { ", generic wording (unknown model family)" } else { "" });
    Ok(Some(Expanded { positive: pos.join(". "), negative, summary }))
}

/// The caller's prompt with the direction appended.
pub fn with_prompt(prompt: &str, e: &Expanded) -> String {
    if e.positive.is_empty() {
        prompt.to_string()
    } else {
        format!("{}. {}", prompt.trim_end().trim_end_matches('.'), e.positive)
    }
}

/// The caller's negative prompt merged with the direction's.
pub fn with_negative(neg: Option<&str>, e: &Expanded) -> Option<String> {
    match (neg.map(str::trim).filter(|n| !n.is_empty()), e.negative.is_empty()) {
        (None, true) => None,
        (Some(n), true) => Some(n.to_string()),
        (None, false) => Some(e.negative.clone()),
        (Some(n), false) => Some(format!("{n}, {}", e.negative)),
    }
}

/// High-frequency energy of a grey region (mean absolute Laplacian), for the "plastic skin" check: a face region
/// far smoother than the reference's scores much lower. `grey` is row-major, `w` wide.
pub fn hf_energy(grey: &[f32], w: usize, x0: usize, y0: usize, x1: usize, y1: usize) -> f64 {
    let h = grey.len() / w.max(1);
    let (x0, y0, x1, y1) = (x0.max(1), y0.max(1), x1.min(w.saturating_sub(1)), y1.min(h.saturating_sub(1)));
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let c = grey[y * w + x];
            let lap = 4.0 * c - grey[y * w + x - 1] - grey[y * w + x + 1] - grey[(y - 1) * w + x] - grey[(y + 1) * w + x];
            sum += lap.abs() as f64;
            n += 1;
        }
    }
    if n == 0 { 0.0 } else { sum / n as f64 }
}

/// "plastic skin": the frame's face-region energy is under `ratio` (default 0.5) of the reference's.
pub fn plastic_skin(frame_energy: f64, reference_energy: f64, ratio: f64) -> bool {
    reference_energy > 0.0 && frame_energy < reference_energy * ratio
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn moon() -> Value {
        json!({"direction": {"series": "moon-woman",
            "camera": {"body": "alexa35", "lens_mm": 85, "aperture": 2.0, "grain": "subtle"},
            "light": {"key": "hard cool rim from behind", "fill": "warm bounce from below", "falloff": "soft"},
            "skin": "natural", "cloth": "physical",
            "motion": {"camera": "slow push-in", "secondary": ["hair", "hem"]}}})
    }

    #[test]
    fn none_without_block() {
        assert_eq!(expand(&json!({"prompt": "x"}), "qwen-image-2.1:q8").unwrap(), None);
    }

    #[test]
    fn natural_skin_needs_approved_series() {
        let r = json!({"direction": {"skin": "natural"}});
        let e = expand(&r, "qwen-image-2.1:q8").unwrap_err();
        assert!(e.contains("moon-woman"), "{e}");
        let r = json!({"direction": {"skin": "natural", "series": "lullaby"}});
        assert!(expand(&r, "z-image-turbo:q8").is_err());
        let r = json!({"direction": {"skin": "stylized", "series": "lullaby"}});
        assert!(expand(&r, "z-image-turbo:q8").is_ok());
    }

    #[test]
    fn qwen_still() {
        let e = expand(&moon(), "qwen-image-2.1:q8").unwrap().unwrap();
        assert!(e.positive.contains("ARRI Alexa 35") && e.positive.contains("85mm") && e.positive.contains("pores"));
        assert!(e.positive.contains("folds"));
        assert!(!e.positive.contains("push-in"), "a still ignores motion");
        assert!(e.negative.contains("airbrushed") && e.negative.contains("weightless"));
    }

    #[test]
    fn zimage_has_no_negative() {
        let e = expand(&moon(), "z-image-turbo:q8").unwrap().unwrap();
        assert!(e.negative.is_empty());
        assert!(e.positive.contains("unretouched"));
    }

    #[test]
    fn wan_video_motion() {
        let e = expand(&moon(), "wan2.2-ti2v-5b:q8").unwrap().unwrap();
        assert!(e.positive.contains("slow push-in") && e.positive.contains("hair and hem drift"));
        assert!(e.positive.contains("secondary motion"));
        assert!(e.negative.contains("morphing face"));
    }

    #[test]
    fn bad_values_refused() {
        assert!(expand(&json!({"direction": {"skin": "pores"}}), "wan:q8").is_err());
        assert!(expand(&json!({"direction": "realistic"}), "wan:q8").is_err());
    }

    #[test]
    fn merges() {
        let e = Expanded { positive: "p".into(), negative: "n".into(), summary: String::new() };
        assert_eq!(with_prompt("a woman.", &e), "a woman. p");
        assert_eq!(with_negative(Some("blurry"), &e).unwrap(), "blurry, n");
        assert_eq!(with_negative(None, &e).unwrap(), "n");
    }

    #[test]
    fn plastic_skin_flags_smooth_region() {
        let w = 16;
        let flat = vec![0.5f32; w * w];
        let noisy: Vec<f32> = (0..w * w).map(|i| if (i / w + i % w) % 2 == 0 { 0.4 } else { 0.6 }).collect();
        let (ef, en) = (hf_energy(&flat, w, 0, 0, w, w), hf_energy(&noisy, w, 0, 0, w, w));
        assert_eq!(ef, 0.0);
        assert!(en > 0.5);
        assert!(plastic_skin(ef, en, 0.5));
        assert!(!plastic_skin(en, en, 0.5));
    }
}
