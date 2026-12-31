//! Rounds whose drafts come from a separate DFlash2 checkpoint (OpenSpec change `draft-with-dflash2-in-generate`): their
//! plan, kernels, launches and memory without a GPU, and the whole round against plain decode on a GB10.
mod common;

use sparkforge::codegen::{self, Generated};
use sparkforge::config::ModelSpec;
use sparkforge::drafter::plan::DrafterPlan;
use sparkforge::drafter::weights::DrafterCheckpoint;
use sparkforge::drafter::{DrafterSpec, MAX_DRAFTS};
use sparkforge::engine::binding::Buffer;
use sparkforge::engine::block_drafter::{chunked_check_tokens, round_check_bytes, window_part};
use sparkforge::engine::program::{DecodeProgram, Stage};
use sparkforge::plan::{self, Bf16Storage, Plan, PlanOpts};
use sparkforge::target::GB10;
use std::collections::BTreeSet;

const FLASH_NEXT: &str = "configs/qwen3.8-flash-next-nvfp4.json";
const DRAFTER: &str = "configs/qwen3.8-flash-next-dflash2.json";

fn read(path: &str) -> String { std::fs::read_to_string(path).unwrap() }

/// The plan `generate --drafter --drafts <drafts>` makes, with or without the 4-bit draft head.
fn planned(m: &ModelSpec, prefill_tokens: u32, ctx: u32, drafts: u32, draft_head: bool) -> Plan {
    let verify_rows = if drafts > 1 { vec![drafts, drafts + 1] } else { vec![2] };
    let p = plan::build_stored(m, &GB10, &PlanOpts { prefill_tokens, ctx, verify_rows, mtp: None }, Bf16Storage::Auto).unwrap().with_block_drafter(drafts).unwrap();
    if draft_head { p.with_draft_head(&(2..=MAX_DRAFTS).collect::<Vec<_>>()).unwrap() } else { p }
}

fn flash_next(drafts: u32, draft_head: bool) -> Plan {
    planned(&ModelSpec::from_json(&read(FLASH_NEXT), None).unwrap(), 2048, 4096, drafts, draft_head)
}

fn drafter(taps: &[u32], target: &Plan) -> DrafterPlan {
    let mut c: serde_json::Value = serde_json::from_str(&read(DRAFTER)).unwrap();
    c["dflash_config"]["target_layer_ids"] = serde_json::json!(taps);
    DrafterPlan::new(&DrafterSpec::from_json(&c.to_string()).unwrap(), target).unwrap()
}

fn generated(g: &Generated) -> BTreeSet<&str> {
    g.kernels.iter().filter(|k| k.status == "generated").map(|k| k.entry.as_str()).collect()
}

/// The round's kernels come without the MTP layer's, and are the ones an MTP round of as many drafts runs.
#[test]
fn a_round_is_generated_without_the_mtp_layer() {
    let shared = ["verify_row_positions", "argmax_rows", "sample_rows_partials", "accept_greedy", "accept_sampled", "state_select", "ple_ngram_rows", "ple_history_save"];
    for drafts in 1..=MAX_DRAFTS {
        let g = codegen::generate(&flash_next(drafts, true));
        let names = generated(&g);
        for name in shared {
            assert!(names.contains(name), "{drafts} drafts: no {name}");
        }
        assert!(!names.iter().any(|n| n.contains("mtp")), "{drafts} drafts: {names:?}");
    }
    let spec = ModelSpec::from_json(&read(FLASH_NEXT), None).unwrap();
    let mtp = plan::build_stored(&spec, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: Some(4) }, Bf16Storage::Auto).unwrap();
    let (with_mtp, alone) = (codegen::generate(&mtp), codegen::generate(&flash_next(4, false)));
    // The entry and its signature up to the body's end at column 0.
    let body = |g: &Generated, name: &str| {
        let source = &g.files.iter().find(|(name, _)| name == "model.cu").unwrap().1;
        let at = source.find(&format!("{name}(const ")).unwrap_or_else(|| panic!("no {name}"));
        source[at..at + source[at..].find("\n}").unwrap()].to_string()
    };
    for name in shared {
        let entry = |g: &Generated| format!("{:?}", g.kernels.iter().find(|k| k.entry == name).unwrap());
        assert_eq!(entry(&with_mtp), entry(&alone));
        assert_eq!(body(&with_mtp, name), body(&alone, name));
    }
    assert!(serde_json::to_value(&mtp).unwrap().get("block_drafts").is_none(), "an MTP plan names the drafter");
}

#[test]
fn a_plan_drafts_one_way_with_a_width_for_its_rows() {
    let spec = ModelSpec::from_json(&read(FLASH_NEXT), None).unwrap();
    let plan = |spec: &ModelSpec, verify_rows: Vec<u32>, mtp| plan::build(spec, &GB10, &PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows, mtp });
    let refused = |p: Plan, drafts| p.with_block_drafter(drafts).unwrap_err().to_string();
    assert!(refused(plan(&spec, vec![], Some(4)), 4).contains("not both"));
    assert!(refused(plan(&spec, vec![4], None), 4).contains("needs the verify width 5"));
    for drafts in [0, 8] {
        assert!(refused(plan(&spec, (2..=8).collect(), None), drafts).contains("outside 1..7"));
    }
    let llama = ModelSpec::from_json(&read("configs/llama-3.1-8b.json"), None).unwrap();
    assert!(refused(plan(&llama, vec![], None), 4).contains("hybrid models only"));
}

/// The target's part of a round is verify, accept and select, and its memory also holds what the drafter reads.
#[test]
fn flash_next_binds_the_targets_part_of_a_round() {
    for (drafts, sample, draft_head) in [(7, false, true), (7, true, true), (3, false, true), (4, false, false), (1, true, false)] {
        let plan = flash_next(drafts, draft_head);
        let (g, program) = (codegen::generate(&plan), DecodeProgram::build(&plan, 1).unwrap());
        let places = program.drafter_places(&drafter(&[5, 15, 25, 35, 45], &plan)).unwrap();
        assert_eq!(places.taps, [6, 16, 26, 36, 46].map(|layer| Stage::MixAttention { layer }));
        let round = program.bind_block_round(&g, sample).unwrap();
        let entries: Vec<&str> = round.launches.iter().map(|l| l.kernel.entry.as_str()).collect();
        let count = |name: &str| entries.iter().filter(|&&e| e == name).count();
        let at = |name: &str| entries.iter().position(|&e| e == name).unwrap_or_else(|| panic!("no {name} in {entries:?}"));
        let (accept, other) = if sample { ("accept_sampled", "accept_greedy") } else { ("accept_greedy", "accept_sampled") };
        assert_eq!((count("verify_row_positions"), count("ple_ngram_rows"), count(accept), count(other), count("state_select")), (1, 1, 1, 0, 1), "{entries:?}");
        assert!(at("verify_row_positions") < at("ple_ngram_rows") && at("ple_ngram_rows") < at(accept) && at(accept) < at("state_select"), "{entries:?}");
        assert!(!entries.iter().any(|e| e.contains("mtp") || e.contains("lm_head_draft")), "{entries:?}");
        // What the drafter writes and reads is in the arena, and every head weight among the buffers to load.
        let all = program.bind_block_speculation(&g, &places, sample).unwrap();
        let arena = program.arena(&all, 4096 + drafts + 1, drafts + 2).unwrap_or_else(|e| panic!("{e:#}"));
        let drafter_plan = drafter(&[5, 15, 25, 35, 45], &plan);
        for (name, buffer) in places.shared {
            let need = drafter_plan.buffers.iter().find(|b| b.name == name).unwrap().bytes;
            let range = arena.range(buffer).unwrap();
            assert!(range.end - range.start >= need && range.start % 16 == 0, "{name}: {range:?} for {need} bytes");
        }
        let row = 4 * 2560 * 2;
        for &tap in &places.taps {
            for (buffer, rows) in [(Buffer::Wide(tap, "wide", drafts + 1), u64::from(drafts) + 1), (Buffer::Output(tap, "wide"), 1)] {
                let range = arena.range(buffer).unwrap();
                assert!(range.end - range.start >= rows * row, "{buffer:?}: {range:?}");
            }
        }
        assert_eq!(places.head.len(), if draft_head { 4 } else { drafter_plan.head_args.len() });
        assert!(places.head.iter().all(|b| all.reads.contains(b)));
    }
}

#[test]
fn a_tap_whose_streams_are_not_stored_is_refused() {
    let plan = flash_next(7, true);
    let program = DecodeProgram::build(&plan, 1).unwrap();
    let refused = |taps: &[u32]| format!("{:#}", program.drafter_places(&drafter(taps, &plan)).unwrap_err());
    let ple = program.stages.iter().position(|s| matches!(s.stage, Stage::Ple { .. })).unwrap();
    let Stage::Moe { layer } = program.stages[ple - 1].stage else { panic!("{:?} before the PLE layer", program.stages[ple - 1].stage) };
    let e = refused(&[layer, 20]);
    assert!(e.contains(&format!("target layer {layer}, right before the PLE layer")), "{e}");
    let e = refused(&[5, 47]);
    assert!(e.contains("target layer 47, the last one"), "{e}");
}

#[test]
fn only_the_prompts_last_window_goes_to_the_drafter() {
    let parts = |prompt: usize, chunk: usize, window| (0..prompt).step_by(chunk).map(|s| window_part(&(s..prompt.min(s + chunk)), prompt, window)).collect::<Vec<_>>();
    // Every position of the window once, in order, and none before it.
    for (prompt, chunk, window) in [(16_384, 2048, 2048), (16_385, 2048, 2048), (133, 64, 32), (133, 64, 100), (20, 64, 32), (1, 64, 32), (64, 64, 64)] {
        let taken: Vec<usize> = parts(prompt, chunk, window).into_iter().flatten().collect();
        assert_eq!(taken, (prompt.saturating_sub(window)..prompt).collect::<Vec<_>>(), "{prompt} tokens in chunks of {chunk}, window {window}");
    }
    assert_eq!(parts(16_384, 2048, 2048).last(), Some(&(14_336..16_384)));
    // The GPU check's chunked prompt is longer than the window, however many chunks the window takes, so its cache
    // comparison never runs over nothing, and the window lies in more than one chunk.
    for (chunk, window) in [(64, 32), (64, 100), (64, 128), (64, 129), (64, 256), (2048, 2048), (16_384, 2048)] {
        let prompt = chunked_check_tokens(chunk, window);
        let used: Vec<_> = parts(prompt, chunk, window).into_iter().filter(|p| !p.is_empty()).collect();
        assert!(prompt > window && used.len() >= 2 && used.iter().map(|p| p.len()).sum::<usize>() == window, "chunks of {chunk}, window {window}: {prompt} tokens, {used:?}");
    }
    assert_eq!(chunked_check_tokens(64, 32), 133);
}

/// One admission covers both models, before either is copied.
#[test]
fn both_models_are_admitted_together() {
    use sparkforge::engine::{memory::DecodeMemory, prefill::ChunkPlan};
    use sparkforge::load_plan::PleMode;
    use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint, HEADROOM_BYTES};
    let dir = resolve_checkpoint_dir(&common::random_checkpoint_of("block_memory", common::tiny_chunk_config())).unwrap();
    let (spec, ck) = (spec_from_checkpoint(&dir, None, None).unwrap(), Checkpoint::open_dir(&dir).unwrap());
    let drafter = DrafterCheckpoint::open(&common::random_drafter("block_memory_drafter", &common::tiny_drafter_config())).unwrap();
    let plan = planned(&spec, 64, 256, 4, false);
    let drafter_plan = DrafterPlan::new(&drafter.spec, &plan).unwrap();
    let (g, program) = (codegen::generate(&plan), DecodeProgram::from_resolved_plan(&plan).unwrap());
    let bound = || program.bind_block_speculation(&g, &program.drafter_places(&drafter_plan).unwrap(), false).unwrap();
    let step = program.bind_with_sampling(&g, false).unwrap();
    let chunk = || ChunkPlan::new(&program, &step, 100).unwrap();
    let prepare = |capacity, chunk| DecodeMemory::prepare_block_round(&program, &bound(), &ck, capacity, chunk, (&drafter, &drafter_plan), 8);
    // The target alone, with the same arena: 5 provisional positions and 6 history slots.
    let target = DecodeMemory::prepare(&program, &bound(), &ck, PleMode::Resident, 128 + 5, 6, Some(chunk())).unwrap();
    let both = prepare(128, Some(chunk())).unwrap();
    assert_eq!((both.weights().bytes, both.arena().bytes()), (target.weights().bytes, target.arena().bytes()));
    let own = drafter.copy_bytes() + drafter.overhead_bytes(&drafter_plan);
    assert_eq!(both.total_bytes(), target.total_bytes() + own);
    assert!(both.total_bytes() > prepare(128, None).unwrap().total_bytes());
    // No MTP cache, though the checkpoint has the layer.
    assert!(program.stages.iter().any(|s| matches!(s.stage, Stage::Qsa { .. })) && spec.hybrid.as_ref().unwrap().mtp_layers > 0);
    assert!(both.arena().range(Buffer::Layer(spec.layers, "qsa_k")).is_err());
    // Memory for the target alone is refused.
    let lock = common::dir("block_admission").join("admission.lock");
    let e = both.admit_in(&lock, || Some(target.total_bytes() + HEADROOM_BYTES)).map(drop).unwrap_err().to_string();
    assert!(e.starts_with("refusing to copy"), "{e}");
    let enough = both.total_bytes() + HEADROOM_BYTES;
    drop(both.admit_in(&lock, || Some(enough)).unwrap());
    // `verify::compare_runs` also keeps a copy of the arena: memory for a run alone is refused.
    let copy = both.arena().bytes();
    // `verify::block_round` keeps more: a second set of drafter buffers, both caches, the tapped streams and that copy.
    let (row, taps) = (drafter_plan.streams as usize * spec.hidden as usize * 2, drafter_plan.spec.taps.len());
    let bytes = |name: &str| drafter_plan.buffers.iter().find(|b| b.name == name).unwrap().bytes;
    let kept = round_check_bytes(&drafter_plan, 90, 133, row, copy).unwrap();
    assert_eq!(kept, drafter_plan.buffers.iter().map(|b| b.bytes).sum::<u64>() + 2 * (bytes("k_cache") + bytes("v_cache")) + (223 * taps * row) as u64 + copy);
    let checked = prepare(128, Some(chunk())).unwrap().with_overhead(kept).unwrap();
    for (short, fits) in [(kept, false), (1, false), (0, true)] {
        assert_eq!(checked.admit_in(&lock, || Some(enough + kept - short)).is_ok(), fits, "{short} bytes short");
    }
    assert!(round_check_bytes(&drafter_plan, usize::MAX, 133, row, copy).is_none());
    let compared = both.with_overhead(copy).unwrap();
    let e = compared.admit_in(&lock, || Some(enough + copy - 1)).map(drop).unwrap_err().to_string();
    assert!(e.starts_with("refusing to copy"), "{e}");
    drop(compared.admit_in(&lock, || Some(enough + copy)).unwrap());
    // A block needs all its rows below the last position either model has.
    let last = drafter_plan.max_pos - 8;
    let e = prepare(last + 1, None).map(drop).unwrap_err().to_string();
    assert!(e.contains(&format!("a block of 8 rows exceed the {} positions", drafter_plan.max_pos)), "{e}");
}

/// On a GB10, rounds of a tiny target and a tiny drafter with random weights against plain decode (`verify::block_round`),
/// with 4 drafts from a block of 8 rows and from one of 5, with 7, and with 1. Run it with `--ignored`.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GB10"]
fn a_round_matches_plain_decode_on_gb10() {
    use sparkforge::drafter::{codegen as drafter_codegen, BlockShape};
    use sparkforge::runtime::Engine;
    use sparkforge::verify::{block_round, compare_runs, recorded_drafts_are_the_rounds, Models};
    use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint};
    const INCLUDE: &str = "/usr/local/cuda/include";
    let dir = resolve_checkpoint_dir(&common::random_checkpoint_of("block_round", common::tiny_chunk_config())).unwrap();
    let (spec, checkpoint) = (spec_from_checkpoint(&dir, None, None).unwrap(), Checkpoint::open_dir(&dir).unwrap());
    let drafter = DrafterCheckpoint::open(&common::random_drafter("block_round_drafter", &common::tiny_drafter_config())).unwrap();
    let prompt: Vec<u32> = (0..40u32).map(|i| (i * 37 + 11) % spec.vocab).collect();
    let mut failed = vec![];
    for (drafts, rows) in [(4, 8), (4, 5), (7, 8), (1, 2)] {
        let plan = planned(&spec, 64, 256, drafts, false);
        let drafter_plan = DrafterPlan::new(&drafter.spec, &plan).unwrap();
        let (generated, drafter_generated) = (codegen::generate(&plan), drafter_codegen::generate(&drafter_plan, &GB10));
        let (engine, drafter_engine) = (Engine::load(&generated, INCLUDE).unwrap(), Engine::load(&drafter_generated, INCLUDE).unwrap());
        // Prompt chunks are captured graphs: the engine's own stream, and no cudarc events inside them.
        unsafe { engine.ctx().disable_event_tracking() };
        let engine = engine.on_new_stream().unwrap();
        let models = Models {
            plan: &plan, generated: &generated, engine: &engine, checkpoint: &checkpoint, drafter_plan: &drafter_plan, drafter_generated: &drafter_generated,
            drafter_engine: &drafter_engine, drafter: &drafter, shape: BlockShape::new(drafts, Some(rows)).unwrap(),
        };
        let checked = block_round(&models, &prompt).unwrap();
        for r in &checked {
            println!("{} {} {}", r.kernel, r.err, r.case);
        }
        failed.extend(checked.iter().filter(|r| r.err != 0.0).map(|r| r.case.clone()));
        // The prompt, two rounds for each accepted count, two runs, the prompt in chunks and its run, the sampled runs.
        assert!(!failed.is_empty() || checked.len() == 1 + 2 * (drafts as usize + 1) + 2 + 2 + 1, "{} rows", checked.len());
        // Runs that end at the last position the memory was planned for, the first prompt token by token, the second in chunks.
        let mut ran = 0;
        compare_runs(&models, &[prompt.clone(), prompt.iter().copied().cycle().take(133).collect()], 23, 64, |i, c| {
            let got: Vec<u32> = std::iter::once(c.rounds.first).chain(c.rounds.outcome.tokens.iter().copied()).collect();
            println!("compare_runs, prompt {i}: {} rounds, {}", c.rounds.outcome.rounds, if got == c.plain { "equal" } else { "DIFFERENT" });
            if got != c.plain { failed.push(format!("prompt {i} to the context limit: got {got:?}, plain decode {:?}", c.plain)); }
            ran += 1;
            Ok(())
        }).unwrap();
        assert_eq!(ran, 2);
        // What the recording saves at each position is what a round there drafts and accepts.
        let (wrong, rounds) = recorded_drafts_are_the_rounds(&models, &prompt, 23).unwrap();
        println!("recorded drafts, {drafts} from {rows} rows: {rounds} rounds compared, {} differ", wrong.len());
        assert!(rounds > 0);
        failed.extend(wrong);
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

/// Loads what the runs on the real models need and calls `run` with the models, the prompts, their ids and whether drafts are
/// scored with the 4-bit head. It needs the memory of both models, so nothing else may be loaded. It fails unless all of these are
/// set: `SPARKFORGE_FLASH_NEXT_CHECKPOINT` and `SPARKFORGE_DFLASH2_CHECKPOINT` name the two checkpoints' directories,
/// `SPARKFORGE_BLOCK_PROMPTS` a JSON list of `{"name", "ids"}`, and `SPARKFORGE_BLOCK_SHAPE` is the drafts a round and the
/// block's rows (`5,8`). `SPARKFORGE_BLOCK_FULL_HEAD=1` scores drafts with the full `lm_head`, as vLLM does, instead of its
/// 4-bit copy.
#[cfg(feature = "cuda")]
fn on_the_checkpoints(run: impl FnOnce(&sparkforge::verify::Models<'_>, &[serde_json::Value], &[Vec<u32>], bool)) {
    use sparkforge::drafter::{codegen as drafter_codegen, BlockShape};
    use sparkforge::runtime::Engine;
    use sparkforge::verify::Models;
    use sparkforge::weights::{resolve_checkpoint_dir, spec_from_checkpoint, Checkpoint};
    let var = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("{name} is not set"));
    let (target, drafter) = (var("SPARKFORGE_FLASH_NEXT_CHECKPOINT"), var("SPARKFORGE_DFLASH2_CHECKPOINT"));
    const INCLUDE: &str = "/usr/local/cuda/include";
    let prompts: Vec<serde_json::Value> = serde_json::from_str(&read(&var("SPARKFORGE_BLOCK_PROMPTS"))).unwrap();
    let ids: Vec<Vec<u32>> = prompts.iter().map(|p| serde_json::from_value(p["ids"].clone()).unwrap()).collect();
    let shape = var("SPARKFORGE_BLOCK_SHAPE");
    let (drafts, rows) = shape.split_once(',').map(|(k, b)| (k.parse().unwrap(), b.parse().unwrap())).expect("SPARKFORGE_BLOCK_SHAPE is <drafts>,<block rows>");
    let dir = resolve_checkpoint_dir(target.as_ref()).unwrap();
    let (spec, checkpoint) = (spec_from_checkpoint(&dir, None, None).unwrap(), Checkpoint::open_dir(&dir).unwrap());
    let drafter = DrafterCheckpoint::open(drafter.as_ref()).unwrap();
    let shape = BlockShape::new(drafts, Some(rows)).unwrap();
    let draft_head = std::env::var("SPARKFORGE_BLOCK_FULL_HEAD").as_deref() != Ok("1");
    let ctx = (ids.iter().map(Vec::len).max().unwrap() + STEPS - 1) as u32 + rows;
    let plan = planned(&spec, sparkforge::engine::prefill::CHUNK_TOKENS, ctx, drafts, draft_head);
    let drafter_plan = DrafterPlan::new(&drafter.spec, &plan).unwrap();
    let (generated, drafter_generated) = (codegen::generate(&plan), drafter_codegen::generate(&drafter_plan, &GB10));
    let (engine, drafter_engine) = (Engine::load(&generated, INCLUDE).unwrap(), Engine::load(&drafter_generated, INCLUDE).unwrap());
    unsafe { engine.ctx().disable_event_tracking() };
    let engine = engine.on_new_stream().unwrap();
    let models = Models {
        plan: &plan, generated: &generated, engine: &engine, checkpoint: &checkpoint, drafter_plan: &drafter_plan, drafter_generated: &drafter_generated,
        drafter_engine: &drafter_engine, drafter: &drafter, shape,
    };
    run(&models, &prompts, &ids, draft_head);
}

/// Output tokens of a run on the real models, and the prompt length above which a prompt goes in as chunks.
#[cfg(feature = "cuda")]
const STEPS: usize = 384;
#[cfg(feature = "cuda")]
const CHUNKS_FROM: usize = 1024;

/// The real models' rounds against plain decode, prompt by prompt, over one load ([`on_the_checkpoints`]). Run it with
/// `--ignored`.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GB10 with nothing else loaded, the target, the drafter and prompts (see the comment)"]
fn the_checkpoints_rounds_match_plain_decode_on_gb10() {
    use sparkforge::speculation::SpecReport;
    on_the_checkpoints(|models, prompts, ids, draft_head| {
        let mut differ = vec![];
        sparkforge::verify::compare_runs(models, ids, STEPS, CHUNKS_FROM, |i, c| {
            let (name, n) = (prompts[i]["name"].as_str().unwrap(), ids[i].len());
            let report = SpecReport::new(models.shape.drafts, false, draft_head, 0.0, None, n, c.rounds.ttft_secs * 1e3, None, c.rounds.first, &c.rounds.outcome, c.rounds.decode_secs)
                .with_block(models.shape.rows, n > CHUNKS_FROM);
            let same = report.output.iter().zip(&c.plain).take_while(|(a, b)| a == b).count();
            let equal = report.output == c.plain;
            println!("{}", serde_json::json!({ "name": name, "equal": equal, "plain_tok_s": (c.plain.len() - 1) as f64 / c.plain_secs, "report": report }));
            if !equal { differ.push(format!("{name}: the first {same} tokens agree, then {:?} against plain decode's {:?}", report.output.get(same), c.plain.get(same))); }
            Ok(())
        }).unwrap();
        assert!(differ.is_empty(), "{differ:#?}");
    });
}

/// Saves the real drafter's scores and accepted counts at every output position (OpenSpec change `record-draft-scores`): one JSON
/// line a prompt, `{"name", "drafts", "block_rows", "recorded"}`, over one load ([`on_the_checkpoints`]). Its times mean nothing.
/// The records go to standard output, which the test harness hides without `--nocapture`. With that comment's variables set, keep them with
///
/// ```sh
/// cargo test --release --features cuda --test block_round the_checkpoints_draft_scores_on_gb10 -- --ignored --exact --nocapture > scores.log
/// ```
///
/// and read the lines that start with `{`, one for each prompt.
#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs a GB10 with nothing else loaded, the target, the drafter and prompts (see the comment)"]
fn the_checkpoints_draft_scores_on_gb10() {
    on_the_checkpoints(|models, prompts, ids, _| {
        sparkforge::verify::record_scores(models, ids, STEPS, CHUNKS_FROM, |i, mut r| {
            assert_eq!((r.output.len(), r.blocks.len()), (STEPS, STEPS - 1));
            // The scores are f32 on the device; more digits only make the file larger.
            r.blocks.iter_mut().flat_map(|b| b.scores.iter_mut().flatten()).for_each(|v| *v = (*v * 1e4).round() / 1e4);
            println!("{}", serde_json::json!({ "name": prompts[i]["name"], "drafts": models.shape.drafts, "block_rows": models.shape.rows, "recorded": r }));
            Ok(())
        }).unwrap();
    });
}
