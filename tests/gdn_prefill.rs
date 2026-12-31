//! Gated DeltaNet at prefill (OpenSpec change `add-gdn-prefill`), host side: the plan, the
//! generated kernel, the checks before a launch and the f64 reference of a chunk.
use serde_json::{json, Value};
use sparkforge::codegen::{self, GDN_PREFILL_KERNEL, GDN_PREFILL_MX8_KERNEL};
use sparkforge::config::ModelSpec;
use sparkforge::fp4::Rng;
use sparkforge::gdn::{conv_step, random_input, step, Chunk, Params, Shape};
use sparkforge::gdn_prefill::{check_gdn, GdnChunk, GdnWeights};
use sparkforge::hc::{bf2f, f2bf};
use sparkforge::input_prefill::{Rows, Span};
use sparkforge::plan::{self, GdnPrefillPlan, Plan, PlanOpts};
use sparkforge::target::{Target, GB10};

const FLASH_NEXT: &str = "configs/qwen3.8-flash-next-nvfp4.json";

fn raw() -> Value {
    serde_json::from_str(&std::fs::read_to_string(FLASH_NEXT).unwrap()).unwrap()
}

fn plan_on(v: &Value, target: &Target) -> Plan {
    plan::build(&ModelSpec::from_json(&v.to_string(), None).unwrap(), target, &PlanOpts { prefill_tokens: 16_384, ctx: 32_768, verify_rows: vec![], mtp: None })
}

fn gdn() -> GdnPrefillPlan {
    plan_on(&raw(), &GB10).gdn_prefill.expect("Flash Next has a Gated DeltaNet prefill plan")
}

/// The plan's note, for a model that gets no kernel.
fn refusal(p: &Plan) -> &str {
    assert!(p.gdn_prefill.is_none());
    assert!(!codegen::generate(p).kernels.iter().any(|k| k.entry.starts_with(GDN_PREFILL_KERNEL)));
    p.notes.iter().find(|n| n.starts_with("no Gated DeltaNet prefill plan")).expect("a note says why")
}

#[test]
fn flash_nexts_layer_is_planned_from_its_shapes() {
    let d = gdn();
    assert_eq!((d.tokens, d.key_heads, d.value_heads, d.head_dim), (16_384, 16, 48, 128));
    // q and k of 16 heads and v of 48; then z of 48 heads, and a and b.
    assert_eq!((d.qkv_rows, d.in_rows, d.out_rows), (10_240, 10_240 + 6144 + 96, 6144));
    assert_eq!((d.block_tokens, d.ctas, d.state_warps, d.prep_warps), (16, 48, 8, 8));
    assert_eq!((d.state_bytes, d.conv_state_bytes), (48 * 128 * 128 * 4, 10_240 * 3 * 2));
    assert!(d.smem_bytes == 94_720 && d.smem_bytes <= GB10.smem_per_block_optin);
}

#[test]
fn a_layer_the_kernel_cannot_run_gets_a_note_and_no_kernel() {
    let mut v = raw();
    v["text_config"]["linear_value_head_dim"] = json!(64);
    let p = plan_on(&v, &GB10);
    assert!(refusal(&p).contains("value heads of 128, this model's are 64"), "{}", refusal(&p));

    // A BF16 input projection has no prefill GEMM, so nothing would compute the kernel's input.
    let mut v = raw();
    v["quantization_config"]["quantized_layers"].as_object_mut().unwrap().retain(|k, _| !k.contains("linear_attn"));
    let p = plan_on(&v, &GB10);
    assert!(refusal(&p).contains("gemm_gdn_in_proj, which computes its input, is not planned"), "{}", refusal(&p));

    let mut small = GB10;
    small.smem_per_block_optin = 90_000;
    assert!(refusal(&plan_on(&raw(), &small)).contains("it needs 94720 B of shared memory"));

    let dense = ModelSpec::from_json(&std::fs::read_to_string("configs/llama-3.1-8b.json").unwrap(), None).unwrap();
    let p = plan::build(&dense, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None });
    assert!(p.gdn_prefill.is_none() && !p.notes.iter().any(|n| n.contains("Gated DeltaNet prefill")));
}

#[test]
fn the_kernel_is_generated_with_the_plans_launch_and_decodes_gate() {
    let p = plan_on(&raw(), &GB10);
    let g = codegen::generate(&p);
    let src = &g.files.iter().find(|(n, _)| n == "model.cu").unwrap().1;
    let k = g.kernels.iter().find(|k| k.entry == GDN_PREFILL_KERNEL).unwrap();
    assert_eq!((k.status, k.grid, k.block, k.dyn_smem), ("generated", [48, 1, 1], 512, 94_720));
    let at = src.find("gdn_prefill(const").unwrap();
    let signature = &src[at + GDN_PREFILL_KERNEL.len() + 1..at + src[at..].find(')').unwrap()];
    let names: Vec<&str> = signature.split(',').map(|a| a.rsplit([' ', '*']).next().unwrap()).collect();
    assert_eq!(names, k.args);
    // The form that writes MXFP8 differs in its output's arguments and in the lines that store it.
    let q = g.kernels.iter().find(|k| k.entry == GDN_PREFILL_MX8_KERNEL).unwrap();
    assert_eq!((q.status, q.grid, q.block, q.dyn_smem), (k.status, k.grid, k.block, k.dyn_smem));
    let at = k.args.iter().position(|&a| a == "y").unwrap();
    assert_eq!(q.args, [&k.args[..at], &["y_q", "y_s"], &k.args[at + 1..]].concat());

    let (prefill, decode) = (codegen::kernel_body(src, GDN_PREFILL_KERNEL).unwrap(), codegen::kernel_body(src, "gdn_recurrence").unwrap());
    // One text for both, so a chunk and a token cannot disagree about a decay.
    let squeeze = |s: &str| s.lines().map(str::trim).collect::<Vec<_>>().join("\n");
    let (prefill, decode) = (squeeze(prefill), squeeze(decode));
    let gate = &decode[decode.find("const float xs = ").unwrap()..];
    let gate = &gate[..gate.find("const float u = ").unwrap() + "const float u = ".len()];
    assert!(gate.lines().count() == 4 && prefill.contains(gate), "{gate}");
    // The two warp groups run different code, where an aligned barrier (as __syncthreads() is) would be undefined.
    let branches = &prefill[prefill.find("if (warp < SW) {").unwrap()..];
    assert!(!branches.contains("__syncthreads") && branches.matches("both_barrier();").count() == 3);
    assert!(src.contains(r#""barrier.cta.sync 0;""#) && src.contains(r#""barrier.cta.sync 1, 256;""#) && src.contains(r#""barrier.cta.sync 2, 256;""#));
    // The copy rings' alignment and the plan's shared memory are compile errors, not slowdowns.
    for assertion in ["static_assert(sizeof(Smem) == 94720", "static_assert(alignof(Block) == 128 && sizeof(Block) % 128 == 0 && sizeof(Smem::raw) % 128 == 0"] {
        assert!(src.contains(assertion), "{assertion}");
    }
    assert!(!src.contains("@GATE@") && !src.contains("@SMEM@"));
}

/// Every kernel is compiled in one module, where a block's shared memory declared twice under one name must have one
/// type: nvcc refuses `char smem[]` after `unsigned char smem[]`, and no other host test would see it. It does accept
/// another alignment.
#[test]
fn shared_memory_of_one_name_is_declared_alike_in_every_kernel() {
    let generated = codegen::generate(&plan_on(&raw(), &GB10));
    let source = &generated.files.iter().find(|(n, _)| n == "model.cu").unwrap().1;
    let mut seen = std::collections::BTreeMap::new();
    for line in source.lines().map(str::trim).filter(|l| l.starts_with("extern __shared__")) {
        let declaration = line.split(';').next().unwrap();
        let name = declaration.split('[').next().unwrap().rsplit(' ').next().unwrap();
        let kind: Vec<_> = declaration.split_whitespace().filter(|word| !word.starts_with("__align__")).collect();
        assert_eq!(*seen.entry(name).or_insert(kind.clone()), kind, "{name} is declared twice, differently");
    }
    assert!(seen.contains_key("smem"));
}

/// Buffers of exactly the size a call of `t` tokens needs, 4 GiB apart.
fn operands(t: u64) -> (GdnWeights, GdnChunk) {
    let mut at = 0u64;
    let mut span = |bytes: u64| { at += 1 << 32; Span { ptr: at, bytes } };
    let w = GdnWeights { conv: span(10_240 * 4 * 2), a_log: span(96), dt_bias: span(96), norm: span(256) };
    let x = GdnChunk { projection: span(t * 16_480 * 2), conv_state: span(61_440), conv_tail: span(61_440), state: span(3_145_728), y: Rows::Bf16(span(t * 6144 * 2)) };
    (w, x)
}

/// The buffers in the order of the call, by the name that a refusal gives them and whether the kernel writes them.
fn buffers<'a>(w: &'a mut GdnWeights, x: &'a mut GdnChunk) -> [(&'static str, bool, &'a mut Span); 9] {
    let Rows::Bf16(y) = &mut x.y else { panic!("a BF16 output") };
    [("the convolution filter", false, &mut w.conv), ("A_log", false, &mut w.a_log), ("dt_bias", false, &mut w.dt_bias), ("the output norm", false, &mut w.norm),
        ("the projection", false, &mut x.projection), ("the convolution state", true, &mut x.conv_state), ("the convolution tail", true, &mut x.conv_tail),
        ("the recurrent state", true, &mut x.state), ("the output", true, y)]
}

#[test]
fn a_chunk_of_no_tokens_or_too_many_is_refused() {
    let d = gdn();
    for t in [1, 16, 100, 16_384] {
        let (w, x) = operands(t);
        check_gdn(&d, &w, &x, t as u32).unwrap();
    }
    let (w, x) = operands(16_385);
    for t in [0, 16_385] {
        assert_eq!(check_gdn(&d, &w, &x, t).unwrap_err().to_string(), format!("a chunk of {t} tokens is not in 1..=16384"));
    }
}

#[test]
fn a_short_null_misaligned_wrapping_or_shared_buffer_is_refused_by_name() {
    let d = gdn();
    // The error of a 100-token call whose buffer `i` is `change`d.
    let refused = |i: usize, change: &dyn Fn(&mut Span)| {
        let (mut w, mut x) = operands(100);
        change(buffers(&mut w, &mut x)[i].2);
        check_gdn(&d, &w, &x, 100).err().map(|e| format!("{e:#}"))
    };
    let (mut w, mut x) = operands(100);
    let all: Vec<(&str, bool, Span)> = buffers(&mut w, &mut x).into_iter().map(|(n, written, s)| (n, written, *s)).collect();
    for (i, &(name, written, _)) in all.iter().enumerate() {
        for (what, change) in [("short", &(|s: &mut Span| s.bytes -= 1) as &dyn Fn(&mut Span)), ("null", &|s| s.ptr = 0), ("misaligned", &|s| s.ptr += 1), ("wrapping", &|s| s.ptr = u64::MAX - 15)] {
            let e = refused(i, change).unwrap_or_else(|| panic!("a {what} buffer for {name} was accepted"));
            assert!(e.contains(name), "{what}: {e}");
        }
        for &(other, other_written, at) in all.iter().filter(|o| o.0 != name) {
            let e = refused(i, &|s| s.ptr = at.ptr);
            if written || other_written {
                let e = e.unwrap_or_else(|| panic!("{name} at {other} was accepted"));
                assert!(e.contains("overlaps") && e.contains(name) && e.contains(other), "{e}");
            } else {
                assert_eq!(e, None, "{name} may share the read-only {other}");
            }
        }
    }
}

/// A small layer: 2 key heads and 4 value heads of 8.
fn small_chunk(tokens: usize) -> Chunk {
    let shape = Shape { key_heads: 2, value_heads: 4, key_head_dim: 8, value_head_dim: 8 };
    let mut rng = Rng(7);
    let params = Params::random(&shape, &mut rng);
    let mut value = |scale: f64| f2bf(((rng.next() >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) * scale);
    let (filter, conv) = ((0..4 * shape.qkv()).map(|_| value(1.0)).collect(), (0..3 * shape.qkv()).map(|_| value(2.0)).collect());
    let state = (0..shape.state_len()).map(|_| bf2f(value(0.1)) as f32).collect();
    let rows = (0..tokens).flat_map(|_| random_input(&shape, &mut rng)).collect();
    Chunk { shape, params, filter, conv, state, rows }
}

#[test]
fn the_chunk_reference_is_decodes_steps_with_its_convolution() {
    let (c, eps) = (small_chunk(9), 1e-6);
    let s = c.shape;
    let mut state: Vec<f64> = c.state.iter().map(|&v| f64::from(v)).collect();
    let (mut conv, mut y) = (c.conv.clone(), vec![]);
    for row in c.rows.chunks_exact(s.in_rows()) {
        let mut input = row.to_vec();
        for ch in 0..s.qkv() {
            let w = &c.filter[4 * ch..][..4];
            let (o, next) = conv_step([conv[3 * ch], conv[3 * ch + 1], conv[3 * ch + 2]], [w[0], w[1], w[2], w[3]], row[ch]);
            input[ch] = f2bf(o);
            conv[3 * ch..][..3].copy_from_slice(&next);
        }
        y.push(step(&s, &c.params, &mut state, &input, eps).unwrap().y);
    }
    assert_eq!(c.conv_after(), conv);
    for hv in 0..s.value_heads {
        let (out, after) = c.head(hv, eps).unwrap();
        let (dv, n) = (s.value_head_dim, s.value_head_dim * s.key_head_dim);
        assert_eq!(after, state[hv * n..][..n], "head {hv}");
        assert!(out.chunks_exact(dv).zip(&y).all(|(o, row)| *o == row[hv * dv..][..dv]), "head {hv}");
    }
    // Fewer tokens than the convolution reaches back keep part of the old state.
    let short = small_chunk(1);
    assert_eq!(short.conv_after()[..3], [short.conv[1], short.conv[2], short.rows[0]]);
}

#[test]
fn operands_moved_off_ties_convolve_to_values_that_fp32_rounds_the_same_way() {
    // The last two taps, and values so large that the SiLU leaves them.
    let mut c = small_chunk(3);
    let qkv = c.shape.qkv();
    c.filter = (0..4 * qkv).map(|i| f2bf(if i % 4 >= 2 { 1.0 } else { 0.0 })).collect();
    c.conv = vec![f2bf(64.5); 3 * qkv];
    let rows = c.shape.in_rows();
    for t in 0..3 {
        c.rows[t * rows..][..qkv].fill(f2bf(64.0));
    }
    // 64.5 + 64 = 128.5, half way between 128 and 129; then 64 + 64 = 128, a BF16 value.
    let before = c.rows.clone();
    c.avoid_ties();
    assert_ne!(c.rows[0], before[0], "the tie moved");
    assert_eq!(c.rows[qkv..rows], before[qkv..rows], "z, a and b are not convolved");
    let (o, _) = conv_step([c.conv[0], c.conv[1], c.conv[2]], [0, 0, f2bf(1.0), f2bf(1.0)], c.rows[0]);
    assert!((o.fract() - 0.5).abs() > 1e-4, "{o}");
    let once = c.rows.clone();
    c.avoid_ties();
    assert_eq!(c.rows, once, "nothing is left to move");
}
