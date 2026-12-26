//! Who speaks when (speaker diarization) without a model: each speech segment (Whisper's, or fixed windows) described
//! by the mean and spread of its MFCCs (the timbre of the voice, not the words), normalised over the recording, then
//! grouped by average-linkage clustering on cosine distance until the closest groups are further apart than a
//! threshold (or until the number of speakers asked for). Pure DSP in Rust: good for two to four clearly different
//! voices (an interview, a narrated video with a guest), not for overlapping speech or many similar voices; a neural
//! speaker-embedding model would do better and can replace `features` later.

use rustfft::{num_complex::Complex, FftPlanner};

pub const RATE: u32 = 16_000;
const WIN: usize = 400; // 25 ms
const HOP: usize = 160; // 10 ms
const NFFT: usize = 512;
const MELS: usize = 40;
const COEFFS: usize = 20;

fn hz_to_mel(f: f64) -> f64 { 2595.0 * (1.0 + f / 700.0).log10() }
fn mel_to_hz(m: f64) -> f64 { 700.0 * (10f64.powf(m / 2595.0) - 1.0) }

fn mel_bank() -> Vec<Vec<f32>> {
    let (lo, hi) = (hz_to_mel(60.0), hz_to_mel(7600.0));
    let pts: Vec<f64> = (0..MELS + 2).map(|i| mel_to_hz(lo + (hi - lo) * i as f64 / (MELS + 1) as f64)).collect();
    let bin = |f: f64| f * NFFT as f64 / RATE as f64;
    (0..MELS).map(|m| {
        let (a, b, c) = (bin(pts[m]), bin(pts[m + 1]), bin(pts[m + 2]));
        (0..NFFT / 2 + 1).map(|k| {
            let k = k as f64;
            (if k >= a && k <= b { (k - a) / (b - a).max(1e-9) } else if k > b && k <= c { (c - k) / (c - b).max(1e-9) } else { 0.0 }) as f32
        }).collect()
    }).collect()
}

/// MFCC frames (20 coefficients, c0 included) of 16 kHz samples.
pub fn mfcc(x: &[f32]) -> Vec<[f32; COEFFS]> {
    if x.len() < WIN {
        return Vec::new();
    }
    let bank = mel_bank();
    let window: Vec<f32> = (0..WIN).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / (WIN - 1) as f32).cos()).collect();
    let fft = FftPlanner::<f32>::new().plan_fft_forward(NFFT);
    let mut out = Vec::new();
    let mut buf = vec![Complex::new(0f32, 0f32); NFFT];
    let mut i = 0;
    while i + WIN <= x.len() {
        for (k, b) in buf.iter_mut().enumerate() {
            *b = if k < WIN { Complex::new((x[i + k] - if k > 0 { 0.97 * x[i + k - 1] } else { 0.0 }) * window[k], 0.0) } else { Complex::new(0.0, 0.0) };
        }
        fft.process(&mut buf);
        let power: Vec<f32> = buf[..NFFT / 2 + 1].iter().map(|c| c.norm_sqr() / NFFT as f32).collect();
        let logmel: Vec<f32> = bank.iter().map(|f| (f.iter().zip(&power).map(|(a, b)| a * b).sum::<f32>() + 1e-10).ln()).collect();
        let mut c = [0f32; COEFFS];
        for (n, cn) in c.iter_mut().enumerate() {
            *cn = logmel.iter().enumerate()
                .map(|(m, v)| v * (std::f32::consts::PI * n as f32 * (m as f32 + 0.5) / MELS as f32).cos()).sum::<f32>();
        }
        out.push(c);
        i += HOP;
    }
    out
}

/// A segment's voice: the mean and standard deviation of c1..c19 over its louder frames.
pub fn features(x: &[f32]) -> Option<Vec<f32>> {
    let frames = mfcc(x);
    if frames.len() < 5 {
        return None;
    }
    // the louder half (c0 is the log energy): silence and breaths say little about the voice
    let mut e: Vec<f32> = frames.iter().map(|f| f[0]).collect();
    e.sort_by(|a, b| a.total_cmp(b));
    let median = e[e.len() / 2];
    let voiced: Vec<&[f32; COEFFS]> = frames.iter().filter(|f| f[0] >= median).collect();
    let n = voiced.len() as f32;
    let mut v = Vec::with_capacity(2 * (COEFFS - 1));
    for k in 1..COEFFS {
        let m = voiced.iter().map(|f| f[k]).sum::<f32>() / n;
        v.push(m);
    }
    for k in 1..COEFFS {
        let m = v[k - 1];
        v.push((voiced.iter().map(|f| (f[k] - m).powi(2)).sum::<f32>() / n).sqrt());
    }
    Some(v)
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let (mut ab, mut aa, mut bb) = (0f32, 0f32, 0f32);
    for (x, y) in a.iter().zip(b) {
        ab += x * y;
        aa += x * x;
        bb += y * y;
    }
    1.0 - ab / (aa.sqrt() * bb.sqrt()).max(1e-9)
}

/// Speaker labels (0, 1, … in order of first appearance) for feature vectors: average-linkage clustering, stopped at
/// `speakers` groups when given, else when the closest groups are more than `threshold` apart (cosine distance).
pub fn cluster(feats: &[Vec<f32>], speakers: Option<usize>, threshold: f32) -> Vec<usize> {
    let n = feats.len();
    if n == 0 {
        return Vec::new();
    }
    // the means are centred on the recording's own average voice only when there are several clear voices: a single
    // voice's segments, centred, would be pure noise and split apart. The raw vectors are compared, each coefficient
    // weighted by its index (liftering), so the timbre (higher coefficients) counts beside the overall tilt.
    let d = feats[0].len();
    let z: Vec<Vec<f32>> = feats.iter().map(|f| (0..d).map(|k| f[k] * (1.0 + (k % (d / 2)) as f32 / 4.0)).collect()).collect();
    let dist: Vec<Vec<f32>> = (0..n).map(|i| (0..n).map(|j| cosine(&z[i], &z[j])).collect()).collect();
    let mut groups: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let link = |a: &Vec<usize>, b: &Vec<usize>| -> f32 {
        a.iter().flat_map(|i| b.iter().map(move |j| (i, j))).map(|(i, j)| dist[*i][*j]).sum::<f32>() / (a.len() * b.len()) as f32
    };
    loop {
        if groups.len() <= 1 || speakers.is_some_and(|s| groups.len() <= s.max(1)) {
            break;
        }
        let mut best = (f32::MAX, 0, 0);
        for i in 0..groups.len() {
            for j in i + 1..groups.len() {
                let l = link(&groups[i], &groups[j]);
                if l < best.0 {
                    best = (l, i, j);
                }
            }
        }
        if speakers.is_none() && best.0 > threshold {
            break;
        }
        let g = groups.remove(best.2);
        groups[best.1].extend(g);
    }
    let mut label = vec![usize::MAX; n];
    let mut order: Vec<(usize, usize)> = groups.iter().enumerate().map(|(gi, g)| (*g.iter().min().unwrap(), gi)).collect();
    order.sort();
    for (new, (_, gi)) in order.iter().enumerate() {
        for &i in &groups[*gi] {
            label[i] = new;
        }
    }
    label
}

/// The distance at which two groups are taken for different speakers: tuned on real voices (two English speakers and
/// a Hindi one, 3 s turns: the same voice's segments 0.05 to 0.09 apart, different voices 0.16 and more).
pub const THRESHOLD: f32 = 0.12;

/// Labels for `segments` (start, end in seconds) of 16 kHz audio; a segment too short to describe takes the label of
/// the nearest one before it (else after it).
pub fn diarize(x: &[f32], segments: &[(f64, f64)], speakers: Option<usize>, threshold: f32) -> Vec<usize> {
    let feats: Vec<Option<Vec<f32>>> = segments.iter().map(|(a, b)| {
        let s = ((a * RATE as f64) as usize).min(x.len());
        let e = ((b * RATE as f64) as usize).clamp(s, x.len());
        features(&x[s..e])
    }).collect();
    let have: Vec<usize> = (0..feats.len()).filter(|i| feats[*i].is_some()).collect();
    let labels = cluster(&have.iter().map(|i| feats[*i].clone().unwrap()).collect::<Vec<_>>(), speakers, threshold);
    let mut out = vec![usize::MAX; segments.len()];
    for (k, i) in have.iter().enumerate() {
        out[*i] = labels[k];
    }
    for i in 0..out.len() {
        if out[i] == usize::MAX {
            out[i] = (0..i).rev().find_map(|j| (out[j] != usize::MAX).then_some(out[j]))
                .or_else(|| (i + 1..out.len()).find_map(|j| (out[j] != usize::MAX).then_some(out[j]))).unwrap_or(0);
        }
    }
    out
}

/// Fixed windows over a recording, for diarizing without a transcript.
pub fn windows(seconds: f64, len: f64) -> Vec<(f64, f64)> {
    let mut v = Vec::new();
    let mut t = 0.0;
    while t < seconds {
        v.push((t, (t + len).min(seconds)));
        t += len;
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A buzzy voice-like sound: a pitch with harmonics shaped by two formants.
    fn voice(f0: f32, formants: (f32, f32), secs: f32, seed: u32) -> Vec<f32> {
        let n = (secs * RATE as f32) as usize;
        let mut s = seed;
        (0..n).map(|i| {
            let t = i as f32 / RATE as f32;
            let mut v = 0.0;
            for h in 1..30 {
                let f = f0 * h as f32;
                let g = (-((f - formants.0) / 300.0).powi(2)).exp() + 0.6 * (-((f - formants.1) / 400.0).powi(2)).exp();
                v += g * (2.0 * std::f32::consts::PI * f * t).sin();
            }
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            v * 0.2 + ((s >> 16) as f32 / 65536.0 - 0.5) * 0.002
        }).collect()
    }

    #[test]
    fn two_voices_are_told_apart() {
        let a = voice(110.0, (700.0, 1200.0), 2.0, 1);
        let b = voice(230.0, (400.0, 2600.0), 2.0, 2);
        let mut x = Vec::new();
        let mut segs = Vec::new();
        for (i, part) in [&a, &b, &a, &b, &a].iter().enumerate() {
            segs.push((i as f64 * 2.0, i as f64 * 2.0 + 2.0));
            x.extend_from_slice(part);
        }
        let l = diarize(&x, &segs, None, 0.12);
        assert_eq!(l, vec![0, 1, 0, 1, 0], "{l:?}");
        assert_eq!(diarize(&x, &segs, Some(1), 0.12), vec![0; 5]);
    }

    #[test]
    fn one_voice_stays_one_speaker() {
        let mut x = Vec::new();
        for i in 0..4 {
            x.extend(voice(120.0 + i as f32 * 3.0, (650.0, 1150.0), 2.0, i));
        }
        let segs = windows(8.0, 2.0);
        assert_eq!(diarize(&x, &segs, None, 0.12), vec![0; 4]);
    }

    #[test]
    fn short_segments_take_a_neighbours_label() {
        let x = voice(110.0, (700.0, 1200.0), 3.0, 5);
        let l = diarize(&x, &[(0.0, 2.0), (2.0, 2.01)], None, 0.12);
        assert_eq!(l, vec![0, 0]);
    }
}
