//! RoPE frequencies and angles, checked against HF transformers' own numbers.
//!
//! `tests/golden/rope_transformers.json` holds the values transformers' rotary-embedding modules
//! produce on the CPU in f32 (`LlamaRotaryEmbedding`, `Qwen4ExpTextRotaryEmbedding`), for the
//! config.json files sparkforge ships. `tools/golden/rope_transformers.py` writes it; the file
//! records the transformers and torch versions and the command. Every f32 is stored as its bit
//! pattern. The same script on spark-5 (Linux aarch64, torch 2.15.0+cu132) writes identical values
//! (sparkforge-probes `SHA-1036-rope-golden/`).
//!
//! Before this test, `verify` and the reference model used the same `rope_inv_freq` as the
//! generator, so the formula was only checked against itself.
use serde_json::Value;
use sparkforge::{codegen, config::ModelSpec, plan, qsa, target::GB10};

fn golden() -> Value {
    serde_json::from_str(&std::fs::read_to_string("tests/golden/rope_transformers.json").unwrap()).unwrap()
}

fn case<'a>(g: &'a Value, name: &str) -> &'a Value {
    g["cases"].as_array().unwrap().iter().find(|c| c["name"] == name).unwrap_or_else(|| panic!("no golden case {name}"))
}

fn f32s(v: &Value) -> Vec<f32> {
    v.as_array().unwrap().iter().map(|h| f32::from_bits(u32::from_str_radix(h.as_str().unwrap(), 16).unwrap())).collect()
}

fn spec(path: &str, edit: impl FnOnce(&mut Value)) -> ModelSpec {
    let mut v: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    edit(&mut v);
    ModelSpec::from_json(&v.to_string(), None).unwrap()
}

/// Distance in units in the last place between two finite f32 of the same sign (0 when equal).
fn ulps(a: f32, b: f32) -> u32 {
    if a == b { return 0; }
    assert_eq!(a.is_sign_negative(), b.is_sign_negative(), "{a} vs {b}");
    a.to_bits().abs_diff(b.to_bits())
}

/// sparkforge's frequencies equal transformers' bit for bit, and so does each angle
/// `pos as f32 * inv[i]` that the kernels and the references form.
///
/// `torch_off` lists `(index, bits)` where torch's own f32 pow, on the host that recorded the
/// golden file, is not the correctly rounded power that sparkforge uses (`qsa::inv_freq`). There
/// sparkforge's frequency must have exactly the listed bits, and transformers' may equal it (a torch
/// backend that rounds the power correctly) or be 1 ulp away. When they differ, the angle and
/// cos/sin checks skip the pair (a 1-ulp frequency moves the angle at position 131071 by more than
/// 1 ulp of cos). Returns the skipped pairs.
#[must_use]
fn assert_frequencies(name: &str, ours: &[f32], c: &Value, torch_off: &[(usize, u32)]) -> Vec<usize> {
    let mut skip = vec![];
    let want = f32s(&c["inv_freq"]);
    assert_eq!(ours.len(), want.len(), "{name}: frequency count");
    for (i, (&a, &b)) in ours.iter().zip(&want).enumerate() {
        if let Some(&(_, bits)) = torch_off.iter().find(|&&(j, _)| j == i) {
            assert_eq!(a.to_bits(), bits, "{name}: inv_freq[{i}] = {a:e} ({:08x}), expected {bits:08x}", a.to_bits());
            match ulps(a, b) {
                0 => {}
                1 => { skip.push(i); continue; }
                d => panic!("{name}: inv_freq[{i}] = {a:e}, transformers {b:e}: {d} ulp apart, expected 0 or torch's 1-ulp pow difference"),
            }
        }
        assert_eq!(a.to_bits(), b.to_bits(), "{name}: inv_freq[{i}] = {a:e}, transformers {b:e}");
        // The kernels embed each frequency as `format!("{v:e}f")`; that literal is the same f32.
        assert_eq!(format!("{a:e}").parse::<f32>().unwrap().to_bits(), a.to_bits(), "{name}: inv_freq[{i}] literal");
    }
    // sparkforge applies no cos/sin scaling for these RoPE types.
    assert_eq!(c["attention_scaling"].as_f64(), Some(1.0), "{name}: attention_scaling");
    assert_positions(name, c);
    for p in c["positions"].as_array().unwrap() {
        let pos = p["position"].as_u64().unwrap();
        let angles = f32s(&p["angle"]);
        assert_eq!(angles.len(), ours.len(), "{name}: one angle per frequency at position {pos}");
        for (i, (&inv, &want)) in ours.iter().zip(&angles).enumerate().filter(|(i, _)| !skip.contains(i)) {
            let ang = pos as f32 * inv;
            assert_eq!(ang.to_bits(), want.to_bits(), "{name}: angle at position {pos}, pair {i}");
        }
    }
    skip
}

/// The golden case holds exactly the four positions the generator records.
fn assert_positions(name: &str, c: &Value) {
    let pos: Vec<u64> = c["positions"].as_array().unwrap().iter().map(|p| p["position"].as_u64().unwrap()).collect();
    assert_eq!(pos, [1, 4095, 32767, 131071], "{name}: positions");
}

/// transformers' cos and sin use NeoX half-split pairs `(i, i + rot/2)` with one angle per pair, and
/// sparkforge's exact sin/cos of the same f32 angle (in f64, as `verify` and the references compute
/// it) rounds to within 1 ulp of transformers' f32 `cos`/`sin`. torch's f32 cos and sin on the CPU
/// are not correctly rounded; they are accurate to about 1 ulp, so exact equality is not expected.
fn assert_cos_sin(name: &str, ours: &[f32], c: &Value, skip: &[usize]) {
    let half = ours.len();
    let mut worst = 0;
    assert_positions(name, c);
    for p in c["positions"].as_array().unwrap() {
        let pos = p["position"].as_u64().unwrap();
        let (cos, sin) = (f32s(&p["cos"]), f32s(&p["sin"]));
        assert_eq!(cos.len(), 2 * half, "{name}: cos width is the rotary dim at position {pos}");
        assert_eq!(sin.len(), 2 * half, "{name}: sin width is the rotary dim at position {pos}");
        for i in 0..half {
            assert_eq!(cos[i].to_bits(), cos[i + half].to_bits(), "{name}: cos pair ({i}, {}) at {pos}", i + half);
            assert_eq!(sin[i].to_bits(), sin[i + half].to_bits(), "{name}: sin pair ({i}, {}) at {pos}", i + half);
            if skip.contains(&i) { continue; }
            let (s, co) = ((pos as f32 * ours[i]) as f64).sin_cos();
            let (du, dv) = (ulps(co as f32, cos[i]), ulps(s as f32, sin[i]));
            assert!(du <= 1 && dv <= 1, "{name}: position {pos}, pair {i}: cos {co:e} vs {:e} ({du} ulp), sin {s:e} vs {:e} ({dv} ulp)", cos[i], sin[i]);
            worst = worst.max(du).max(dv);
        }
    }
    eprintln!("{name}: worst cos/sin difference from transformers {worst} ulp");
}

#[test]
fn llama3_scaled_frequencies_match_transformers() {
    let g = golden();
    let c = case(&g, "llama-3.1-8b-llama3");
    assert_eq!(c["rope_type"], "llama3");
    let m = spec("configs/llama-3.1-8b.json", |_| {});
    assert!(m.rope_scaling.is_some());
    assert_eq!(c["rotary_dim"].as_u64(), Some(m.head_dim as u64), "Llama rotates the whole head");
    let inv = codegen::rope_inv_freq(&m);
    let skip = assert_frequencies("llama3", &inv, c, &[]);
    assert!(skip.is_empty());
    assert_cos_sin("llama3", &inv, c, &skip);
}

#[test]
fn default_frequencies_match_transformers() {
    let g = golden();
    let c = case(&g, "llama-3.1-8b-default");
    assert_eq!(c["rope_type"], "default");
    let m = spec("configs/llama-3.1-8b.json", |v| { v.as_object_mut().unwrap().remove("rope_scaling"); });
    assert!(m.rope_scaling.is_none());
    let inv = codegen::rope_inv_freq(&m);
    let skip = assert_frequencies("default", &inv, c, &[]);
    assert!(skip.is_empty());
    assert_cos_sin("default", &inv, c, &skip);
    // The default frequencies differ from the llama3 ones, so the two cases check different math.
    assert_ne!(c["inv_freq"], case(&g, "llama-3.1-8b-llama3")["inv_freq"]);
}

/// Qwen3-30B-A3B (theta 1e6). torch's CPU pow on the recording host gives `1e6 ** (74/128)` as
/// 2942.727051, not the correctly rounded 2942.727295 (the exact value is 2942.727176), so
/// inv_freq[37] is the one frequency in these files that sparkforge does not copy bit for bit: the
/// two differ by 1 ulp (3.398208e-4 against transformers' 3.3982084e-4). At position 131071 that
/// moves the angle by about 4e-6 rad.
#[test]
fn qwen3_frequencies_match_transformers() {
    let g = golden();
    let c = case(&g, "qwen3-30b-a3b");
    assert_eq!(c["module"], "Qwen3MoeRotaryEmbedding");
    let m = spec("configs/qwen3-30b-a3b.json", |_| {});
    assert!(m.rope_scaling.is_none() && m.hybrid.is_none());
    assert_eq!(c["rotary_dim"].as_u64(), Some(m.head_dim as u64));
    let inv = codegen::rope_inv_freq(&m);
    // 0x39b229fa = 1 / 2942.727295 (the correctly rounded power) in f32; transformers has 0x39b229fb.
    let off = [(37, 0x39b229fa)];
    let skip = assert_frequencies("qwen3", &inv, c, &off);
    assert_cos_sin("qwen3", &inv, c, &skip);
}

/// Flash Next: transformers' `Qwen4ExpTextRotaryEmbedding` with text positions (T = H = W) through
/// its interleaved mrope path. With equal components every index takes the same angle, so the
/// result is plain RoPE on the leading `int(head_dim * partial_rotary_factor)` dimensions, which is
/// what the hybrid attention and QSA indexer kernels (and their references) compute.
#[test]
fn flash_next_partial_mrope_frequencies_match_transformers() {
    let g = golden();
    let c = case(&g, "qwen3.8-flash-next");
    assert_eq!(c["module"], "Qwen4ExpTextRotaryEmbedding");
    assert_eq!(c["rope_type"], "default");
    let m = spec("configs/qwen3.8-flash-next-nvfp4.json", |_| {});
    let h = m.hybrid.as_ref().unwrap();
    assert!(h.mrope.interleaved);
    let rot = h.mrope.rotary_dim(m.head_dim);
    assert_eq!(c["rotary_dim"].as_u64(), Some(rot as u64), "rotary dim (head_dim {}, factor {})", m.head_dim, h.mrope.partial_rotary_factor);
    // The QSA indexer rotates the same leading dims of its own 128-wide heads, with the model's
    // position embeddings (transformers passes the indexer the same cos/sin).
    let qi = plan::plan_qsa_indexer(&m, h, &GB10).unwrap();
    assert_eq!(qi.rotary_dim, rot);
    let inv = qsa::inv_freq(m.rope_theta, rot);
    let skip = assert_frequencies("flash-next", &inv, c, &[]);
    assert!(skip.is_empty());
    assert_cos_sin("flash-next", &inv, c, &skip);
}

/// sparkforge truncates `head_dim * partial_rotary_factor` as transformers' `int(...)` does, rather
/// than rounding; the two differ when the product has a fraction of one half or more.
#[test]
fn rotary_dim_truncates_like_transformers() {
    use sparkforge::config::rotary_dim;
    assert_eq!(rotary_dim(256, 0.25), 64);
    assert_eq!(rotary_dim(128, 1.0), 128);
    assert_eq!(rotary_dim(128, 0.35), 44); // int(44.8)
    assert_eq!(rotary_dim(96, 0.3), 28); // int(28.799999999999997)
    assert_eq!(rotary_dim(80, 0.5), 40);
}
