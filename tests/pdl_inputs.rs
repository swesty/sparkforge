//! No kernel that waits for its predecessor (PDL) reads step data as constant memory.
//!
//! Such a kernel can be resident while an earlier kernel of the step still writes its input. A load through a
//! `const T* __restrict__` parameter, or an explicit `__ldg`, is `ld.global.nc`: it promises that the data does not
//! change while the kernel runs. `gemv_mtp_hc_up_m8` read wrong values that way with every load after its wait
//! (knowledge/playbooks/hyperconnection.md, "Tried"), so the order of loads and waits is not enough.
use sparkforge::codegen::{self, Generated};
use sparkforge::config::ModelSpec;
use sparkforge::engine::binding::{BoundDecode, Buffer};
use sparkforge::engine::program::DecodeProgram;
use sparkforge::plan::{self, Bf16Storage, PlanOpts};
use sparkforge::target::GB10;
use std::collections::BTreeSet;

const FLASH_NEXT: &str = "configs/qwen3.8-flash-next-nvfp4.json";
const OTHERS: [&str; 3] = ["configs/llama-3.1-8b.json", "configs/qwen3-30b-a3b.json", "configs/inkling-2-mini.json"];

/// Pointers the generated kernels may load with `__ldg`: weights, their scales and the 12-bit tables, by the name
/// each load site uses.
const CONSTANT_POINTERS: [&str; 10] = ["gscale", "gs", "sfg", "sfu", "sf", "S", "table", "range", "escapes", "experts"];

/// The weight parameters a local pointer with one of those names may be made from.
const WEIGHT_BASES: [&str; 11] = ["SF", "gscale", "sfg", "Td", "Ti", "Ed", "Ei", "table_down", "table_inject", "escapes_down", "escapes_inject"];

/// Helpers that load weights with `__ldg`; every call passes them weight parameters.
const LDG_HELPERS: [&str; 4] = ["decode8", "mx8_dot", "mx8_dot_rolled", "mx8_rows_acc"];

fn spec(config: &str) -> ModelSpec { ModelSpec::from_json(&std::fs::read_to_string(config).unwrap(), None).unwrap() }

/// Flash Next with every verify width, or with the MTP round's kernels (which are generated for one width).
fn flash_next(storage: Bf16Storage, mtp: bool) -> (plan::Plan, Generated) {
    let opts = PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: if mtp { vec![] } else { (2..=8).collect() }, mtp: mtp.then_some(4) };
    let p = plan::build_stored(&spec(FLASH_NEXT), &GB10, &opts, storage).unwrap();
    let g = codegen::generate(&p);
    (p, g)
}

fn other(config: &str) -> Generated {
    codegen::generate(&plan::build(&spec(config), &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None }))
}

fn params(src: &str, entry: &str) -> Vec<String> {
    let at = src.find(&format!("\n{entry}(")).or_else(|| src.find(&format!(" void {entry}(")).map(|i| i + 5))
        .unwrap_or_else(|| panic!("{entry} has source")) + entry.len() + 2;
    let end = at + src[at..].find(") {").expect("a parameter list");
    src[at..end].split(',').map(|p| p.split_whitespace().collect::<Vec<_>>().join(" ")).collect()
}

/// Whether `param` points to const data, with the qualifier on either side of the type (`const T*` or `T const*`).
fn points_to_const(param: &str) -> bool {
    param.rsplit_once('*').is_some_and(|(pointee, _)| pointee.split(|c: char| !(c.is_alphanumeric() || c == '_')).any(|w| w == "const"))
}

fn declared_constant(param: &str) -> bool { points_to_const(param) && param.contains("__restrict__") }

fn constant_name(param: &str) -> bool {
    points_to_const(param) && CONSTANT_POINTERS.contains(&param.rsplit([' ', '*']).next().unwrap())
}

/// Whether nothing in a step or round writes `buffer`: checkpoint weights, and the tables the engine fills once
/// before it launches a graph.
fn constant(buffer: &Buffer) -> bool {
    match buffer {
        Buffer::Weight(..) | Buffer::ModelWeight(..) | Buffer::Packed(..) | Buffer::Null => true,
        Buffer::Layer(_, name) => matches!(*name, "attn_hc_norm" | "mlp_hc_norm" | "final_hc_norm"),
        Buffer::Scratch(name) => matches!(*name, "select_copies" | "select_copy_count" | "row_copies" | "row_copy_count" | "ple_multipliers" | "ple_sizes"
            | "ple_offsets" | "ple_shard_weights" | "ple_shard_scales"),
        _ => false,
    }
}

/// Every step input of a waiting launch that its kernel declares constant, or takes under a name `__ldg` may load through.
fn constant_step_inputs(src: &str, lists: &[BoundDecode]) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for l in lists.iter().flat_map(|b| &b.launches).filter(|l| l.pdl && l.kernel.status == "generated") {
        let ps = params(src, &l.kernel.entry);
        assert_eq!(ps.len(), l.args.len(), "{}: {ps:?}", l.kernel.entry);
        for (p, buffer) in ps.iter().zip(&l.args).filter(|(p, b)| (declared_constant(p) || constant_name(p)) && !constant(b)) {
            found.insert(format!("{} `{p}` <- {buffer:?}", l.kernel.entry));
        }
    }
    found
}

fn launch_lists<'a>(p: &'a plan::Plan, g: &'a Generated, mtp: bool) -> Vec<BoundDecode<'a>> {
    let program = DecodeProgram::build(p, 1).unwrap();
    let mut lists = vec![program.bind(g).unwrap(), program.bind_with_sampling(g, true).unwrap()];
    if !mtp {
        lists.extend((2..=8).map(|m| program.bind_verify(g, m).unwrap()));
        return lists;
    }
    lists.extend([program.bind_verify(g, 5).unwrap(), program.bind_state_select(g).unwrap()]);
    for (sampled, share) in [(false, false), (false, true), (true, false), (true, true)] {
        lists.push(program.bind_speculation(g, sampled, share).unwrap());
    }
    lists.extend(program.bind_mtp_prefill(g).unwrap());
    lists
}

#[test]
fn no_waiting_launch_declares_a_step_input_constant() {
    for (storage, mtp) in [(Bf16Storage::Auto, false), (Bf16Storage::Auto, true), (Bf16Storage::Checkpoint, false), (Bf16Storage::Checkpoint, true)] {
        let (p, g) = flash_next(storage, mtp);
        let src = &g.files[0].1;
        let lists = launch_lists(&p, &g, mtp);
        assert!(lists.iter().flat_map(|b| &b.launches).filter(|l| l.pdl).count() > 1000, "the lists hold the step's launches");
        assert_eq!(constant_step_inputs(src, &lists), BTreeSet::new(), "{storage:?}, MTP {mtp}");
        // The check sees a declaration put back, in either spelling.
        for input in ["const bf16* __restrict__ in", "bf16 const* __restrict__ in"] {
            let edited = src.replacen("gdn_recurrence(const bf16* in,", &format!("gdn_recurrence({input},"), 1);
            let found = constant_step_inputs(&edited, &lists);
            assert!(!found.is_empty() && found.iter().all(|f| f.starts_with(&format!("gdn_recurrence `{input}`"))), "{found:?}");
        }
    }
}

/// `src` without comments and without the bodies of the kernels that do not wait.
fn waiting_code(src: &str, g: &Generated) -> String { without_kernels(src, g, |entry| !g.pdl.iter().any(|w| w == entry)) }

fn without_kernels(src: &str, g: &Generated, drop: impl Fn(&str) -> bool) -> String {
    let mut code = codegen::strip_comments(src);
    for k in g.kernels.iter().filter(|k| k.status == "generated" && drop(&k.entry)) {
        let Some(body) = codegen::kernel_body(src, &k.entry) else { continue };
        let at = body.as_ptr() as usize - src.as_ptr() as usize;
        code.replace_range(at..at + body.len(), &" ".repeat(body.len()));
    }
    code
}

/// The names `__ldg` loads through.
fn ldg_pointers(code: &str) -> BTreeSet<String> {
    code.match_indices("__ldg(").map(|(i, call)| {
        let arg = code[i + call.len()..].trim_start_matches(|c: char| !(c.is_alphabetic() || c == '_'));
        arg.split(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap().to_string()
    }).collect()
}

/// Local pointers that carry a name from `CONSTANT_POINTERS` but are not made from a weight parameter.
fn renamed_step_data(code: &str) -> Vec<String> {
    let word = |c: char| c.is_alphanumeric() || c == '_';
    code.split([';', '{', '}']).filter_map(|statement| {
        let (left, value) = statement.split_once('=')?;
        let (kind, name) = left.trim().rsplit_once(|c: char| !word(c))?;
        let pointer = kind.trim_end().trim_end_matches("const").trim_end().ends_with('*');
        let from_weights = value.split(|c: char| !word(c)).any(|w| WEIGHT_BASES.contains(&w));
        (pointer && CONSTANT_POINTERS.contains(&name) && !from_weights).then(|| statement.trim().to_string())
    }).collect()
}

/// The helpers outside a kernel that load through `__ldg`. A helper's parameter name says nothing about what its
/// callers pass, so each one is listed in `LDG_HELPERS` after its calls were read.
fn ldg_helpers(src: &str, g: &Generated) -> BTreeSet<String> {
    let code = without_kernels(src, g, |_| true);
    code.match_indices("__ldg(").map(|(i, _)| {
        let head = &code[code[..i].rfind("__device__").expect("a helper")..i];
        head[..head.find('(').unwrap()].split_whitespace().last().unwrap().to_string()
    }).collect()
}

/// `__ldg` makes the same promise whatever the declaration says. Helpers outside a kernel count too: the sparse
/// attention kernels read the K/V rows an earlier kernel of the step appended through one.
#[test]
fn waiting_kernels_use_ldg_only_on_weights() {
    let [flash, flash16, mtp, mtp16] = [(Bf16Storage::Auto, false), (Bf16Storage::Checkpoint, false), (Bf16Storage::Auto, true), (Bf16Storage::Checkpoint, true)]
        .map(|(s, m)| flash_next(s, m).1);
    let others = OTHERS.map(other);
    for g in [&flash, &flash16, &mtp, &mtp16].into_iter().chain(&others) {
        let code = waiting_code(&g.files[0].1, g);
        let other: Vec<String> = ldg_pointers(&code).into_iter().filter(|p| !CONSTANT_POINTERS.contains(&p.as_str())).collect();
        assert!(other.is_empty(), "{}: {other:?}", g.arch);
        assert_eq!(renamed_step_data(&code), Vec::<String>::new(), "{}", g.arch);
        let helpers: Vec<String> = ldg_helpers(&g.files[0].1, g).into_iter().filter(|h| !LDG_HELPERS.contains(&h.as_str())).collect();
        assert!(helpers.is_empty(), "{}: {helpers:?}", g.arch);
    }
    let edit = |g: &Generated, from: &str, to: &str| {
        let src = &g.files[0].1;
        assert!(src.contains(from), "{from}");
        waiting_code(&src.replacen(from, to, 1), g)
    };
    assert!(ldg_pointers(&edit(&flash, "a = p[0]; b = p[1];", "a = __ldg(p); b = __ldg(p + 1);")).contains("p"), "the check sees a helper's load put back");
    assert!(ldg_pointers(&edit(&mtp16, "const int e = ids[slot];", "const int e = __ldg(ids + slot);")).contains("ids"), "checkpoint storage with MTP is read");
    let renamed = edit(&flash, "const int e = ids[slot];", "const int* experts = ids; const int e = __ldg(experts + slot);");
    assert_eq!(renamed_step_data(&renamed), ["const int* experts = ids"], "the check sees step data under a weight's name");
    let helper = flash.files[0].1.replacen("const float gate = *sg;", "const float gate = read_gate(sg);", 1);
    assert!(helper.contains("read_gate(sg)"));
    let helper = format!("__device__ float read_gate(const float* gs) {{ return __ldg(gs); }}\n{helper}");
    assert!(ldg_helpers(&helper, &flash).contains("read_gate"), "the check sees step data passed to a helper under a weight's name");
}

/// The dense models' launches are not bound by `DecodeProgram`, so their waiting kernels are checked by parameter name.
#[test]
fn the_other_models_waiting_kernels_declare_only_weights_constant() {
    for config in OTHERS {
        let g = other(config);
        assert!(!g.pdl.is_empty(), "{config}");
        for entry in &g.pdl {
            for p in params(&g.files[0].1, entry).iter().filter(|p| declared_constant(p)) {
                let name = p.rsplit(' ').next().unwrap();
                assert!(["W", "S", "SF", "gscale", "Ws", "Ss", "g"].contains(&name), "{config}, {entry}: {p}");
            }
        }
    }
}
