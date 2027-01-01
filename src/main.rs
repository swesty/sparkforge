use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use sparkforge::{codegen, config::{ModelSpec, WeightFormat}, plan, target::GB10};
use std::path::{Path, PathBuf};

#[derive(Parser)]
#[command(name = "sparkforge", about = "Model-specialized kernels for DGX Spark (GB10/SM121)")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Clone, Copy, ValueEnum)]
enum Fmt { Auto, Bf16, W4a16, Nvfp4 }

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, ValueEnum)]
enum PleArg { Disk, Resident }

/// An option that is turned on or off.
#[cfg(feature = "cuda")]
#[derive(Clone, Copy, ValueEnum)]
enum Switch { On, Off }

/// `--bf16-storage`: how BF16 decode matrices are held in GPU memory.
#[derive(Clone, Copy, ValueEnum)]
enum Storage {
    /// As the checkpoint stores them, 2 bytes a weight
    Checkpoint,
    /// Lossless 12-bit rows for each eligible matrix of a hybrid model (lm_head when BF16 and
    /// untied, the HyperConnection down and injection matrices when the mixer has 4 streams);
    /// planning fails on an eligible matrix no 12-bit kernel takes
    Bf12,
    /// As bf12 for each eligible matrix a 12-bit kernel takes; any other keeps its stored form and
    /// the plan notes say why. A model with no hybrid mixer plans as with checkpoint
    Auto,
}

impl From<Storage> for plan::Bf16Storage {
    fn from(s: Storage) -> Self {
        match s {
            Storage::Checkpoint => plan::Bf16Storage::Checkpoint,
            Storage::Bf12 => plan::Bf16Storage::Bf12,
            Storage::Auto => plan::Bf16Storage::Auto,
        }
    }
}

/// Spec (resolved onto the checkpoint's modules) and opened checkpoint for a checkpoint directory
/// (config.json beside the weights).
fn open_checkpoint(dir: &std::path::Path) -> Result<(ModelSpec, sparkforge::weights::Checkpoint)> {
    // One opened directory for the config, the index and every shard.
    let dir = &sparkforge::weights::resolve_checkpoint_dir(dir)?;
    let mut spec = ModelSpec::from_json(&sparkforge::weights::read_config(dir)?, None)?;
    let ck = sparkforge::weights::Checkpoint::open_dir(dir)?;
    // Formats are priced by the modules this checkpoint actually holds.
    spec.resolve_modules(ck.tensors.keys().map(String::as_str))?;
    Ok((spec, ck))
}

fn checkpoint_plan(spec: &ModelSpec) -> plan::Plan {
    plan::build(spec, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None })
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

#[derive(Subcommand)]
enum Cmd {
    /// Print the derived shapes, kernel choices, and memory/throughput budget.
    Plan {
        #[command(flatten)]
        c: Common,
        /// Print the plan as JSON instead
        #[arg(long)]
        json: bool,
    },
    /// List every reason a config.json can't be planned and every key the parser doesn't read.
    Gaps {
        /// Path to a Hugging Face config.json
        config: PathBuf,
        /// Also write the report as JSON to this path
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Correctness gate over a step-pipe engine (`generate --serve-steps`): `--requests` prints the
    /// request lines that drive it teacher-forced over an onboarding oracle bundle's prompts, and
    /// `--answers` judges the transcript of its answers against the oracle's reference (top-1
    /// tokens, logprobs and activations). Limits come from the oracle's noise floor: errors and top-1
    /// disagreement at most 1.5 times it (1/64 for an error whose floor is zero; 96.5% agreement always
    /// passes), and mean log-likelihood within 3 standard errors of its noise. Exits 1 on FAIL. The gate never runs the engine: for example
    /// `(set -euo pipefail; t=$(mktemp -d); sparkforge gate --oracle O --requests | <engine> > "$t/answers"; sparkforge gate --oracle O --answers "$t/answers")`.
    Gate {
        /// The oracle's fixed-set bundle (manifest.json, floor.json, reference/ and floor/)
        #[arg(long)]
        oracle: PathBuf,
        /// Also gate the held-out bundle from the same oracle run
        #[arg(long)]
        held_out: Option<PathBuf>,
        /// Print the request lines (fixed set, then held-out) on stdout instead of judging
        #[arg(long, conflicts_with_all = ["answers", "json"], required_unless_present = "answers")]
        requests: bool,
        /// The engine's answers to those requests, one line each, as a regular file
        #[arg(long)]
        answers: Option<PathBuf>,
        /// Also write the report as JSON to this path
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Model-onboarding harness (the Python package in harness/): `sparkforge onboard --help`.
    /// Finds harness/ beside the binary (<exe dir>/harness, <exe dir>/../harness, or
    /// <exe dir>/../../harness for a binary in target/<profile>/), or at $SPARKFORGE_HARNESS.
    /// Runs it with `uv run --project <harness>`, or with $SPARKFORGE_PYTHON when that is set.
    #[command(disable_help_flag = true)]
    Onboard {
        /// Arguments passed to the harness unchanged
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    /// Write specialized CUDA source + manifest.json into --out.
    Emit {
        #[command(flatten)]
        c: Common,
        #[arg(long, default_value = "build")]
        out: PathBuf,
    },
    /// Compile with NVRTC for sm_121a and load every generated kernel (needs --features cuda on a Spark).
    #[cfg(feature = "cuda")]
    Load {
        #[command(flatten)]
        c: Common,
        #[arg(long, default_value = "/usr/local/cuda/include")]
        cuda_include: String,
    },
    /// Open a safetensors checkpoint directory (with its config.json) and validate it against the plan.
    Weights {
        /// Checkpoint directory containing config.json and model.safetensors (or an index + shards)
        dir: PathBuf,
    },
    /// GEMVs on real checkpoint weights against an f64 reference (needs --features cuda on a Spark).
    #[cfg(feature = "cuda")]
    VerifyWeights {
        dir: PathBuf,
        /// Check this DFlash2 drafter checkpoint instead, with the embedding and lm_head of `dir`: its
        /// drafts on the blocks of --recording against those the reference implementation made
        #[arg(long, requires = "recording")]
        drafter: Option<PathBuf>,
        /// Directory sparkforge-probes `SHA-884-dflash2-reference/record.py` wrote
        #[arg(long, requires = "drafter")]
        recording: Option<PathBuf>,
        #[arg(long, default_value = "/usr/local/cuda/include")]
        cuda_include: String,
        #[arg(long, default_value_t = 0x5eed)]
        seed: u64,
    },
    /// Copy a hybrid checkpoint into GPU memory, experts repacked for the decode GEMV, then read
    /// samples back and compare them with the checkpoint (needs --features cuda on a Spark).
    #[cfg(feature = "cuda")]
    LoadWeights {
        dir: PathBuf,
        /// Where the PLE n-gram table lives: read from the checkpoint per token, or copied whole.
        #[arg(long, value_enum, default_value = "disk")]
        ple: PleArg,
        /// Tokens of PLE rows to read in the disk-mode timing (1 to 1048576).
        #[arg(long, default_value_t = 4096, value_parser = clap::value_parser!(u32).range(1..=1 << 20))]
        gather_tokens: u32,
        /// Maximum pending io_uring reads of each reader thread, so up to this times
        /// --gather-threads in all. Zero selects serial pread.
        #[arg(long, default_value_t = 256, value_parser = clap::value_parser!(u32).range(0..=256))]
        gather_queue_depth: u32,
        /// Reader threads for a gather of more reads than the queue depth, each with its own ring.
        #[arg(long, default_value_t = sparkforge::load_plan::PleReader::CHUNK_THREADS,
            value_parser = clap::value_parser!(u32).range(1..=i64::from(sparkforge::load_plan::PleReader::MAX_THREADS)))]
        gather_threads: u32,
        /// Time disk PLE gathering and uploading without loading model weights to the GPU.
        #[arg(long)]
        gather_only: bool,
        /// After the read-back, check the MoE prefill layer against the decode MoE chain on the
        /// loaded weights (layers 0 and 47, 64 random tokens).
        #[arg(long, conflicts_with = "gather_only")]
        check_moe_prefill: bool,
        /// Load only the 4-bit copy of lm_head that draft kernels read (quantized from the
        /// checkpoint's BF16 matrix), read all of it back, and check its GEMV on it. It needs under
        /// 2 GB, not the whole model's memory.
        #[arg(long, conflicts_with_all = ["gather_only", "check_moe_prefill"])]
        draft_head: bool,
        #[arg(long, default_value = "/usr/local/cuda/include")]
        cuda_include: String,
    },
    /// Run every generated kernel on the GPU against a CPU reference (needs --features cuda on a Spark).
    #[cfg(feature = "cuda")]
    Verify {
        #[command(flatten)]
        c: Common,
        #[arg(long, default_value = "/usr/local/cuda/include")]
        cuda_include: String,
        /// Also time each kernel (weights rotated so they cannot sit in L2).
        #[arg(long)]
        bench: bool,
        /// Also check each BF16 and MXFP8 width variant (--verify-rows) with its activations
        /// staged a K tile at a time and read through L1/L2 instead of staged, timed beside the
        /// generated kernel (an experiment: the plan's kernels stage every row whole)
        #[arg(long, requires = "bench")]
        width_staging: bool,
        #[arg(long, default_value_t = 0x5eed)]
        seed: u64,
        /// Also write every result row, the overall pass and the environment as JSON to this path
        #[arg(long)]
        json: Option<PathBuf>,
        /// Plan around the config's gaps (as `sparkforge gaps` lists them) instead of stopping at the
        /// first: check every kernel for the features the planner can plan, list each skipped
        /// blocking gap, and mark the result partial
        #[arg(long)]
        allow_gaps: bool,
        /// Directory of route files from a real prefill (`l<LL>.bin`, sparkforge-probes
        /// `SHA-759-moe-prefill-routes/routes`): the grouped NVFP4 prefill checks replay them.
        /// Without it those checks are reported as skipped.
        #[arg(long)]
        moe_routes: Option<PathBuf>,
        /// Also run the MTP layer's draft program on the checkpoint's real weights in front of the
        /// decode step over this prompt (comma-separated token ids, fewer than the indexer's
        /// budget), holding each of its stages to an f64 reference. Needs --checkpoint and --mtp;
        /// it loads the whole model
        #[arg(long, value_delimiter = ',', requires = "checkpoint")]
        mtp_prompt: Vec<u32>,
        /// Prompt token ids (comma-separated) for the verify pass check on the checkpoint's weights
        /// (needs `--checkpoint` and `--mtp`): plain steps over the prompt as the reference, then
        /// for every accepted count a verify pass at a position near its end, `state_select` and
        /// plain steps after it, all compared bit for bit
        #[arg(long, value_delimiter = ',', requires = "checkpoint")]
        verify_prompt: Vec<u32>,
        /// Prompt token ids (comma-separated) for the index-sharing check on the checkpoint's
        /// weights (needs `--checkpoint` and `--mtp`): the MTP catch-up over the prompt, then for
        /// every accepted count drafts 2..k with index sharing, each list compared exactly with
        /// the recorded selection plus its causal tail and each attention output with an f64
        /// reference
        #[arg(long, value_delimiter = ',', requires = "checkpoint")]
        shared_draft_prompt: Vec<u32>,
        /// Check the DFlash2 drafter of this config.json beside the model, instead of the model's own
        /// kernels: every drafter kernel at every block size, and with --bench whole draft passes
        #[arg(long, conflicts_with_all = ["allow_gaps", "moe_routes", "width_staging", "verify_rows", "mtp", "mtp_prompt", "verify_prompt", "shared_draft_prompt"])]
        drafter: Option<PathBuf>,
    },
    /// Text generation on a Spark. Dense BF16 uses batched prefill and supports reference
    /// checks. Flash Next NVFP4 uses one CUDA graph per prompt chunk and one replay per decode token.
    #[cfg(feature = "cuda")]
    Generate {
        /// Checkpoint directory containing config.json and the safetensors
        dir: PathBuf,
        /// Prompt as comma-separated token ids (the prompt is pre-tokenized)
        #[arg(long, value_delimiter = ',', required_unless_present = "serve_steps")]
        tokens: Vec<u32>,
        /// Tokens to generate after the prompt
        #[arg(long, default_value_t = 32)]
        steps: usize,
        /// Flash Next sampling temperature. Zero selects greedy decode.
        #[arg(long, default_value_t = 0.0, value_parser = parse_temperature)]
        temperature: f32,
        /// Flash Next RNG seed for positive temperature. Defaults to a random seed.
        #[arg(long)]
        seed: Option<u64>,
        /// Compare the prefill's logits and those of the next N-1 steps with the CPU reference, streamed
        /// from the checkpoint (the reference runs the whole prompt first)
        #[arg(long, default_value_t = 0)]
        check: usize,
        /// tokenizer.json to print the prompt and the output as text
        #[arg(long)]
        tokenizer: Option<PathBuf>,
        /// Also time decode steps at these context lengths
        #[arg(long, value_delimiter = ',')]
        bench_ctx: Vec<usize>,
        /// Also time the prefill of prompts of these lengths (the prompt repeated), from an empty cache
        #[arg(long, value_delimiter = ',')]
        bench_prefill: Vec<usize>,
        /// Flash Next: ingest the prompt with one decode step per token instead of prompt chunks. Slow,
        /// and not the same arithmetic: decode keeps activations in BF16 that chunks round to FP8 and FP4.
        /// With --mtp, the MTP prefill then runs beside each step instead of after the chunks
        #[arg(long)]
        token_by_token: bool,
        /// Flash Next: run the prompt's HyperConnection combine and down product in two kernels, which
        /// round where decode does. The default does both in one pass over the streams: faster, with the
        /// norm factor applied after a BF16 rounding
        #[arg(long, conflicts_with = "token_by_token")]
        hc_exact: bool,
        /// Flash Next: give the same output in every run of the same build, prompt and options on one machine
        /// (above temperature 0, with the same --seed). The default can differ from run to run even at
        /// temperature 0, because the prompt's routed experts are added in the order they finish in. This adds
        /// them in a fixed order, which makes the prompt slower and takes 1.68 GB more memory
        #[arg(long, conflicts_with = "token_by_token")]
        repeatable: bool,
        #[arg(long, default_value = "/usr/local/cuda/include")]
        cuda_include: String,
        /// Also write the --bench-ctx timings (every step, median, tok/s, ceiling) and the
        /// environment as JSON to this path; with --mtp or --drafter, the speculative run's report (tok/s,
        /// rounds, mean emitted per round, acceptance by draft position, output ids)
        #[arg(long)]
        json: Option<PathBuf>,
        /// Flash Next: capture the decode graph with plain edges only, so no kernel starts before
        /// the previous one finishes (programmatic dependent launch off)
        #[arg(long)]
        no_pdl: bool,
        /// Flash Next: how BF16 decode matrices are held in GPU memory. `auto` packs lm_head and the
        /// HyperConnection down matrices into lossless 12-bit rows where a 12-bit kernel takes them
        /// (the same output bits, three quarters of the bytes read per token) [default: auto]
        #[arg(long, value_enum)]
        bf16_storage: Option<Storage>,
        /// Serve the step pipe instead (dense BF16, or Flash Next's decode graph, which then also runs
        /// prefills, token by token): read one JSON request per line on stdin
        /// (`{"prefill": [ids], "id": "hex"}`, `{"decode": id, "activations": true, "id": "hex"}` or
        /// `{"score": id, "id": "hex"}`) and answer each on stdout with its id, the predicted
        /// position's top-1 token, the logprob of the token a decode consumed or a score names and,
        /// on request, the residual stream at every layer boundary. Protocol: `sparkforge::serve`.
        /// Diagnostics go to stderr.
        #[arg(long, conflicts_with_all = ["tokens", "steps", "temperature", "seed", "check", "tokenizer", "bench_ctx", "bench_prefill", "token_by_token", "hc_exact", "repeatable", "json", "no_pdl", "mtp", "mtp_index_share", "mtp_draft_head", "drafter", "drafts", "drafter_block", "ple"])]
        serve_steps: bool,
        /// With --serve-steps: positions the KV cache holds, the longest prefill plus its decode
        /// steps [default: 8192, or max_position_embeddings if smaller]
        #[arg(long)]
        capacity: Option<usize>,
        /// Flash Next: speculative decoding with K drafts per round (1 to 4) from the checkpoint's
        /// MTP layer, verified in one K + 1 row pass. Needs the PLE table resident. Prints, and with
        /// --json writes, time to first token, tok/s, rounds and acceptance by draft position
        #[arg(long, value_name = "K")]
        mtp: Option<u32>,
        /// With --mtp: whether drafts after the first in a round reuse the first draft's indexer
        /// selection [default: the checkpoint's `index_share_for_mtp_iteration`, on when it is not
        /// set, as vLLM serves Flash Next]
        #[arg(long, value_enum, value_name = "on|off")]
        mtp_index_share: Option<Switch>,
        /// With --mtp or --drafter: whether drafts are scored with a 4-bit copy of lm_head, made while the model
        /// loads (about 0.36 GB more memory), instead of the full head. The full head still checks
        /// every draft, so from the same prompt state greedy output is the same. Prompt chunks can differ
        /// between runs at a near tie: compare with --repeatable [default: on where the model can
        /// have the copy]
        #[arg(long, value_enum, value_name = "on|off")]
        mtp_draft_head: Option<Switch>,
        /// Flash Next: speculative decoding with drafts from the DFlash2 checkpoint in this directory, verified as
        /// --mtp's are. Needs the PLE table resident
        #[arg(long, value_name = "DIR", conflicts_with = "mtp")]
        drafter: Option<PathBuf>,
        /// With --drafter: the drafts a round verifies, 1 to 7, or auto: 2, 4, 6 or 7, chosen every round from how sure
        /// the drafter is of them [default: auto with a block of 8 rows, else 5 or one fewer than the block's rows]
        #[arg(long, value_name = "K|auto", requires = "drafter")]
        drafts: Option<sparkforge::speculation::Drafts>,
        /// With --drafter: the rows of the drafter's block, K + 1 to 8 [default: the block the drafter was trained with]
        #[arg(long, value_name = "ROWS", requires = "drafter")]
        drafter_block: Option<u32>,
        /// Flash Next: where the PLE n-gram table lives [default: resident with --mtp or --drafter, else disk].
        /// Resident, it takes about 29 GB more GPU memory and prompt chunks copy their PLE rows on the
        /// GPU instead of reading them from the checkpoint files
        #[arg(long, value_enum)]
        ple: Option<PleArg>,
    },
    /// The onboarding judge's null responder: answer each step-pipe request on stdin at once,
    /// computing nothing, so the judge can time the pipe itself (`sparkforge::judge::timing`).
    #[command(hide = true)]
    NullSteps,
}

/// Decode steps timed at each `--bench-ctx` length, after 2 warm-up steps, each from a cleared cache.
#[cfg(feature = "cuda")]
const BENCH_STEPS: usize = 32;

/// Prefills timed at each `--bench-prefill` length, after one warm-up, each from a cleared cache.
#[cfg(feature = "cuda")]
const BENCH_PREFILLS: usize = 3;

#[cfg(feature = "cuda")]
fn parse_temperature(value: &str) -> std::result::Result<f32, String> {
    let temperature = value.parse::<f32>().map_err(|e| e.to_string())?;
    if temperature.is_finite() && temperature >= 0.0 {
        Ok(temperature)
    } else {
        Err("temperature must be finite and nonnegative".into())
    }
}

#[cfg(feature = "cuda")]
struct Sampling {
    temperature: f32,
    seed: Option<u64>,
}

/// How prompt chunks add the routed experts' rows with and without `--repeatable`.
#[cfg(feature = "cuda")]
fn combine(repeatable: bool) -> sparkforge::moe_prefill::Combine {
    use sparkforge::moe_prefill::Combine;
    if repeatable { Combine::Ordered } else { Combine::Atomic }
}

#[cfg(feature = "cuda")]
impl Sampling {
    /// The run's seed, a random one unless it was given; none for greedy decode.
    fn seed(&self) -> Result<Option<u64>> {
        use std::io::Read;
        if self.temperature == 0.0 { return Ok(None); }
        if self.seed.is_some() { return Ok(self.seed); }
        let mut bytes = [0; 8];
        std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
        Ok(Some(u64::from_le_bytes(bytes)))
    }
}

/// `generate --mtp`: plans, binds and admits speculative decode before CUDA starts (task 2.2; spec
/// weight-loading), so a load that does not fit is refused before any weight is copied; then loads
/// the model, captures the step and every speculative program, takes the prompt in chunks with
/// the MTP prefill after it (task 5.5, design D7; with `token_by_token`, one target step per
/// position with the MTP prefill beside it, task 5.2) and runs rounds in batches, reading the result
/// ring once per batch (task 5.3, D8). Prints, and with `--json` writes, the throughput and
/// acceptance (spec speculative-decoding).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn speculate_flash_next(
    spec: &ModelSpec, checkpoint: &sparkforge::weights::Checkpoint, open_secs: f64, prompt: &[u32], steps: usize,
    tokenizer: Option<&std::path::Path>, token_by_token: bool, hc_exact: bool, repeatable: bool, cuda_include: &str, sampling: Sampling, pdl: bool, storage: plan::Bf16Storage,
    drafts: u32, index_share: bool, draft_head: bool, json: Option<(&std::path::Path, &[&std::path::Path])>,
) -> Result<()> {
    use anyhow::Context;
    use sparkforge::engine::{memory::DecodeMemory, prefill::{ChunkPlan, CHUNK_TOKENS}, program::DecodeProgram, speculate};
    anyhow::ensure!(!prompt.is_empty() && steps > 0, "need a prompt and at least one step");
    anyhow::ensure!(prompt.iter().all(|&t| t < spec.vocab), "a prompt token is past the vocabulary of {}", spec.vocab);
    let capacity = u32::try_from(prompt.len().checked_add(steps - 1)
        .ok_or_else(|| anyhow::anyhow!("Flash Next decode capacity overflows"))?)?;
    let room = capacity.checked_add(drafts + 1).filter(|&r| r <= spec.max_pos).ok_or_else(|| anyhow::anyhow!(
        "{capacity} positions and {} provisional ones exceed max_position_embeddings {}", drafts + 1, spec.max_pos))?;
    let plan = plan::build_stored(spec, &GB10, &plan::PlanOpts { prefill_tokens: CHUNK_TOKENS, ctx: room, verify_rows: vec![], mtp: Some(drafts) }, storage)?;
    let plan = if hc_exact { plan.with_hc_exact()? } else { plan };
    let (plan, full_head) = if draft_head { sparkforge::speculation::with_draft_head(plan, &[]) } else { (plan, None) };
    if let Some(reason) = full_head {
        println!("{reason}");
    }
    let draft_head = plan.draft_head().is_some();
    for note in plan.notes.iter().filter(|n| n.starts_with("BF16 storage")) {
        println!("{note}");
    }
    let manifest = codegen::generate(&plan);
    let program = DecodeProgram::from_resolved_plan(&plan)?;
    let sample = sampling.temperature > 0.0;
    let bound = program.bind_speculation(&manifest, sample, index_share)?;
    // The step's own launches, which prompt chunks read (the graph's main capture).
    let step = program.bind_with_sampling(&manifest, sample)?;
    let memory = if token_by_token {
        DecodeMemory::prepare_round(&program, &bound, checkpoint, capacity)?
    } else {
        let chunk = ChunkPlan::new(&program, &step, u32::try_from(prompt.len())?).and_then(|chunk| chunk.require_complete().map(|()| chunk))
            .context("this model's prompt cannot run in chunks; --token-by-token ingests it with decode's kernels")?
            .with_combine(combine(repeatable));
        println!("prefill plan: chunks of up to {} tokens, the MTP prefill after them", chunk.tokens());
        DecodeMemory::prepare_round_chunked(&program, &bound, checkpoint, capacity, chunk, u32::try_from(prompt.len())?)?
    };
    let seed = sampling.seed()?;
    let decoder = tokenizer.map(sparkforge::tokenizer::Decoder::from_file).transpose()?;
    let admission = memory.admit()?;
    println!("--mtp {drafts} (index sharing {}, {} draft head): admitted {:.2} GiB of weights (PLE table resident) and {:.2} GiB of arena ({} positions, {} GDN conv history slots)",
        if index_share { "on" } else { "off" }, if draft_head { "4-bit" } else { "full" }, gib(memory.weights().bytes), gib(memory.arena().bytes()), room, drafts + 2);
    let engine = sparkforge::runtime::Engine::load(&manifest, cuda_include)?;
    // SAFETY: everything below runs on the engine's one new stream. cudarc's events would be recorded
    // inside the prompt chunks' graphs.
    unsafe { engine.ctx().disable_event_tracking() };
    let engine = engine.on_new_stream()?;
    let stream = engine.stream().clone();
    let device = memory.allocate(&stream, checkpoint, &admission)?;
    println!("load: checkpoint opened in {open_secs:.1} s, weights copied in {:.1} s and read back in {:.1} s",
        device.weights.load_secs, device.weights.verify_secs);
    // The binders and the arena use the same manifest, exact checkpoint, and address layout.
    let (mut graph, programs) = unsafe { speculate::capture(&engine, stream, &program, &manifest, &memory, device, sample, index_share, pdl)? };
    // The chunks' own memory is allocated under the same admission, which the run lets go after it.
    let mut chunked = speculate::Chunked { engine: &engine, generated: &manifest, step: &step, admission: Some(admission) };
    if let Some(seed) = seed {
        println!("temperature: {}, seed: {seed}", sampling.temperature);
    }
    if let Some(decoder) = &decoder {
        println!("prompt ({} tokens): {:?}", prompt.len(), decoder.decode(prompt));
    }
    let sampled = seed.map(|seed| speculate::Sampled { temperature: f64::from(sampling.temperature), seed });
    // The capacity holds the prompt and every output token, and the plan's room the round's
    // provisional positions past them.
    let run = unsafe { speculate::run(&mut graph, programs, &program, &memory, checkpoint, prompt, steps, sampled, &[], Some(&mut chunked))? };
    let mut report = sparkforge::speculation::SpecReport::new(drafts, index_share, draft_head, sampling.temperature, seed, prompt.len(),
        run.ttft_secs * 1e3, run.mtp_secs.map(|s| s * 1e3), run.first, &run.outcome, run.decode_secs);
    for line in report.lines() {
        println!("{line}");
    }
    if let Some(decoder) = &decoder {
        println!("output: {:?}", decoder.decode(&report.output));
    }
    if let Some((path, inputs)) = json {
        report.env = Some(sparkforge::runtime::cuda_env(engine.ctx()));
        sparkforge::results::write_json(path, inputs, &report)?;
    }
    Ok(())
}

/// `generate --drafter`: [`speculate_flash_next`] with drafts from the DFlash2 checkpoint `drafter`, `shape` a round
/// (OpenSpec change `draft-with-dflash2-in-generate`). One admission covers both models, before CUDA starts.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn draft_flash_next(
    spec: &ModelSpec, checkpoint: &sparkforge::weights::Checkpoint, open_secs: f64, prompt: &[u32], steps: usize,
    tokenizer: Option<&std::path::Path>, token_by_token: bool, hc_exact: bool, repeatable: bool, cuda_include: &str, sampling: Sampling, pdl: bool, storage: plan::Bf16Storage,
    drafter: &sparkforge::drafter::weights::DrafterCheckpoint, shape: sparkforge::drafter::BlockShape, auto: bool, draft_head: bool, json: Option<(&std::path::Path, &[&std::path::Path])>,
) -> Result<()> {
    use anyhow::Context;
    use sparkforge::drafter::{self as d, plan::DrafterPlan};
    use sparkforge::speculation::{Chooser, CountRule, AUTO_DRAFTS};
    use sparkforge::engine::{block_drafter, graph::DecodeGraph, memory::DecodeMemory, prefill::{ChunkPlan, CHUNK_TOKENS}, program::DecodeProgram, speculate};
    anyhow::ensure!(!prompt.is_empty() && steps > 0, "need a prompt and at least one step");
    anyhow::ensure!(prompt.iter().all(|&t| t < spec.vocab), "a prompt token is past the vocabulary of {}", spec.vocab);
    let capacity = u32::try_from(prompt.len().checked_add(steps - 1).context("Flash Next decode capacity overflows")?)?;
    let max_pos = spec.max_pos.min(drafter.spec.max_pos);
    anyhow::ensure!(capacity.checked_add(shape.rows).is_some_and(|end| end <= max_pos),
        "{capacity} positions and a block of {} rows exceed the {max_pos} positions both models have", shape.rows);
    // The full head scores all the drafts at once, on a kernel of that width.
    let verify_rows = if auto { AUTO_DRAFTS.iter().map(|k| k + 1).collect() } else if shape.drafts > 1 { vec![shape.drafts, shape.drafts + 1] } else { vec![2] };
    let plan = plan::build_stored(spec, &GB10, &plan::PlanOpts { prefill_tokens: CHUNK_TOKENS, ctx: capacity + shape.rows, verify_rows, mtp: None }, storage)?;
    let plan = if auto { plan.with_draft_counts(&AUTO_DRAFTS)? } else { plan.with_block_drafter(shape.drafts)? };
    let plan = if hc_exact { plan.with_hc_exact()? } else { plan };
    let (plan, full_head) = if draft_head { sparkforge::speculation::with_draft_head(plan, &(2..=d::MAX_DRAFTS).collect::<Vec<_>>()) } else { (plan, None) };
    if let Some(reason) = full_head {
        println!("{reason}");
    }
    let draft_head = plan.draft_head().is_some();
    for note in plan.notes.iter().filter(|n| n.starts_with("BF16 storage")) {
        println!("{note}");
    }
    let drafter_plan = DrafterPlan::new(&drafter.spec, &plan)?;
    let (manifest, drafter_manifest) = (codegen::generate(&plan), d::codegen::generate(&drafter_plan, &GB10));
    let program = DecodeProgram::from_resolved_plan(&plan)?;
    let sample = sampling.temperature > 0.0;
    let bound = program.bind_block_speculation(&manifest, &program.drafter_places(&drafter_plan)?, sample)?;
    let step = program.bind_with_sampling(&manifest, sample)?;
    let chunk = if token_by_token { None } else {
        let chunk = ChunkPlan::new(&program, &step, u32::try_from(prompt.len())?).and_then(|chunk| chunk.require_complete().map(|()| chunk))
            .context("this model's prompt cannot run in chunks; --token-by-token ingests it with decode's kernels")?
            .with_combine(combine(repeatable));
        println!("prefill plan: chunks of up to {} tokens, the last {} positions also for the drafter", chunk.tokens(), drafter_plan.longest_context());
        Some(chunk)
    };
    let memory = DecodeMemory::prepare_block_round(&program, &bound, checkpoint, capacity, chunk, (drafter, &drafter_plan), shape.rows)?;
    let seed = sampling.seed()?;
    let decoder = tokenizer.map(sparkforge::tokenizer::Decoder::from_file).transpose()?;
    let admission = memory.admit()?;
    println!("--drafter: {}{} drafts a round from blocks of {} rows, {} draft head: admitted {:.2} GiB of weights (PLE table resident), {:.2} GiB of arena ({} positions) and {:.2} GiB for the drafter",
        if auto { "up to " } else { "" }, shape.drafts, shape.rows, if draft_head { "4-bit" } else { "full" }, gib(memory.weights().bytes), gib(memory.arena().bytes()), memory.capacity(),
        gib(drafter.copy_bytes() + drafter_plan.buffer_bytes()));
    let engine = sparkforge::runtime::Engine::load(&manifest, cuda_include)?;
    let drafter_engine = sparkforge::runtime::Engine::load(&drafter_manifest, cuda_include).context("compiling the drafter's kernels")?;
    // SAFETY: everything below runs on the engine's one new stream. cudarc's events would be recorded
    // inside the prompt chunks' graphs.
    unsafe { engine.ctx().disable_event_tracking() };
    let engine = engine.on_new_stream()?;
    let stream = engine.stream().clone();
    let device = memory.allocate(&stream, checkpoint, &admission)?;
    println!("load: checkpoint opened in {open_secs:.1} s, weights copied in {:.1} s and read back in {:.1} s",
        device.weights.load_secs, device.weights.verify_secs);
    // The binders and the arena use the same manifests, exact checkpoints, and address layout.
    let mut graph = unsafe { DecodeGraph::capture(&engine, stream, &step, &memory, device, pdl) }.context("capturing the decode step")?;
    let loaded = block_drafter::Drafter::load(&mut graph, &program, (&manifest, &engine), &drafter_plan, &drafter_manifest, &drafter_engine, drafter, shape)?;
    let programs = unsafe { block_drafter::capture(&mut graph, &program, &loaded, sample, pdl) }?;
    // The chunks' own memory is allocated under the same admission, which the run lets go after it.
    let mut chunked = speculate::Chunked { engine: &engine, generated: &manifest, step: &step, admission: Some(admission) };
    if let Some(seed) = seed {
        println!("temperature: {}, seed: {seed}", sampling.temperature);
    }
    if let Some(decoder) = &decoder {
        println!("prompt ({} tokens): {:?}", prompt.len(), decoder.decode(prompt));
    }
    let sampled = seed.map(|seed| speculate::Sampled { temperature: f64::from(sampling.temperature), seed });
    // The capacity holds the prompt and every output token, and the memory a round's provisional positions past them.
    let mut rule = CountRule::new();
    let chooser = auto.then_some(&mut rule as &mut dyn Chooser);
    let run = unsafe { block_drafter::run(&mut graph, programs, &loaded, &program, &memory, checkpoint, prompt, steps, sampled, &[], Some(&mut chunked), chooser) }?;
    let mut report = sparkforge::speculation::SpecReport::new(shape.drafts, false, draft_head, sampling.temperature, seed, prompt.len(),
        run.ttft_secs * 1e3, None, run.first, &run.outcome, run.decode_secs).with_block(shape.rows, !token_by_token);
    if auto { report = report.with_chosen(&run.outcome); }
    for line in report.lines() {
        println!("{line}");
    }
    if let Some(decoder) = &decoder {
        println!("output: {:?}", decoder.decode(&report.output));
    }
    if let Some((path, inputs)) = json {
        report.env = Some(sparkforge::runtime::cuda_env(engine.ctx()));
        sparkforge::results::write_json(path, inputs, &report)?;
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn generate_flash_next(
    spec: &ModelSpec, checkpoint: &sparkforge::weights::Checkpoint, open_secs: f64, prompt: &[u32], steps: usize,
    tokenizer: Option<&std::path::Path>, bench_prefill: &[usize], token_by_token: bool, hc_exact: bool, repeatable: bool, cuda_include: &str, sampling: Sampling, pdl: bool, storage: plan::Bf16Storage,
    ple: sparkforge::load_plan::PleMode,
) -> Result<()> {
    use sparkforge::engine::{binding::Buffer, chunk::ChunkRunner, graph::DecodeGraph, memory::DecodeMemory,
        ple::PleHash, prefill::{ChunkPlan, CHUNK_TOKENS}, program::DecodeProgram};
    use anyhow::Context;
    use sparkforge::load_plan::{PleMode, PleReader};
    anyhow::ensure!(!prompt.is_empty() && steps > 0, "need a prompt and at least one step");
    anyhow::ensure!(prompt.iter().all(|&t| t < spec.vocab), "a prompt token is past the vocabulary of {}", spec.vocab);
    anyhow::ensure!(bench_prefill.iter().all(|&l| l >= 1), "a prefill length of 0");
    anyhow::ensure!(!token_by_token || bench_prefill.is_empty(), "--bench-prefill times prompt chunks, which --token-by-token turns off");
    let positions = prompt.len().checked_add(steps - 1).ok_or_else(|| anyhow::anyhow!("Flash Next decode capacity overflows"))?;
    let capacity = u32::try_from(bench_prefill.iter().copied().fold(positions, usize::max))?;
    anyhow::ensure!(capacity <= spec.max_pos, "{capacity} positions exceed max_position_embeddings {}", spec.max_pos);
    let plan = plan::build_stored(spec, &GB10, &plan::PlanOpts { prefill_tokens: CHUNK_TOKENS, ctx: capacity, verify_rows: vec![], mtp: None }, storage)?;
    let plan = if hc_exact { plan.with_hc_exact()? } else { plan };
    for note in plan.notes.iter().filter(|n| n.starts_with("BF16 storage")) {
        println!("{note}");
    }
    let manifest = codegen::generate(&plan);
    let program = DecodeProgram::from_resolved_plan(&plan)?;
    let sample = sampling.temperature > 0.0;
    let bound = program.bind_with_sampling(&manifest, sample)?;
    bound.require_complete()?;
    let chunk = if token_by_token {
        None
    } else {
        let longest = bench_prefill.iter().copied().fold(prompt.len(), usize::max);
        let longest = u32::try_from(longest)?;
        let chunk = ChunkPlan::new(&program, &bound, longest).and_then(|chunk| chunk.require_complete().map(|()| chunk))
            .context("this model's prompt cannot run in chunks; --token-by-token ingests it with decode's kernels")?
            .with_combine(combine(repeatable));
        let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
        println!("prefill plan: chunks of up to {} tokens: {:.1} MiB of values between stages, {:.1} MiB of MoE scratch",
            chunk.tokens(), mib(chunk.values().bytes()), mib(chunk.moe_scratch()));
        Some(chunk)
    };
    // Resident, prompt chunks copy their rows on the device and only decode steps read them on the
    // host, one token at a time (SHA-1458).
    let threads = if chunk.is_some() && ple == PleMode::Disk { PleReader::CHUNK_THREADS } else { 1 };
    let memory = DecodeMemory::prepare(&program, &bound, checkpoint, ple, capacity, 1, chunk)?;
    let table = &memory.weights().ple_table;
    let hash = PleHash::new(spec, checkpoint, table)?;
    let mut reader = PleReader::with_threads(PleReader::MAX_DEPTH, threads)?;
    let (row_count, row_bytes) = table.gather_size(1)?;
    let mut rows = Vec::with_capacity(row_count);
    let mut packed = vec![0; usize::try_from(row_bytes)?];
    let decoder = tokenizer.map(sparkforge::tokenizer::Decoder::from_file).transpose()?;

    let seed = sampling.seed()?;
    // What the header holds before a prompt of `len` tokens, besides zeros. The arena initializes the
    // RNG offset to zero, and forced prompt replays leave it there.
    let header = |len: usize| -> Result<Vec<(&'static str, Vec<u8>)>> {
        let Some(seed) = seed else { return Ok(vec![]) };
        Ok(vec![("temperature", f64::from(sampling.temperature).to_le_bytes().to_vec()), ("seed", seed.to_le_bytes().to_vec()),
            ("sample_start", u32::try_from(len - 1)?.to_le_bytes().to_vec())])
    };
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let where_ple = match ple {
        PleMode::Resident => format!("resident ({:.2} GiB of the weights)",
            gib(memory.weights().buffers.iter().filter(|b| b.group == "ple_table").map(|b| b.bytes).sum())),
        PleMode::Disk => "on disk".to_string(),
    };
    // Before the CUDA context and any copy, so a resident table that does not fit costs nothing.
    let admission = memory.admit().with_context(|| format!("{:.2} GiB of weights with the PLE table {where_ple} plus {:.2} GiB of buffers do not fit{}",
        gib(memory.weights().bytes), gib(memory.total_bytes() - memory.weights().bytes),
        if ple == PleMode::Resident { "; --ple disk leaves the table on disk" } else { "" }))?;
    let engine = sparkforge::runtime::Engine::load(&manifest, cuda_include)?;
    // SAFETY: everything below runs on the engine's one new stream. cudarc's events would be recorded
    // inside the prompt chunks' graphs.
    unsafe { engine.ctx().disable_event_tracking() };
    let engine = engine.on_new_stream()?;
    let stream = engine.stream().clone();
    let device = memory.allocate(&stream, checkpoint, &admission)?;
    // Startup cost, which SHA-1269's page-cache advice trades against the driver's allocations.
    println!("load: checkpoint opened in {open_secs:.1} s, weights copied in {:.1} s and read back in {:.1} s; PLE table {where_ple}",
        device.weights.load_secs, device.weights.verify_secs);
    println!("MemAvailable: {:.1} GiB before the copy, {} with the weights resident", gib(device.weights.mem_available_before),
        device.weights.mem_available_after.map_or("unknown".into(), |a| format!("{:.1} GiB", gib(a))));
    // The binder and arena use the same manifest, exact checkpoint, and address layout.
    let mut graph = unsafe { DecodeGraph::capture(&engine, stream, &bound, &memory, device, pdl)? };
    println!("PDL: {} of {} launches behind programmatic edges", graph.programmatic_edges(), bound.launches.len());
    if let Some(seed) = seed {
        println!("temperature: {}, seed: {seed}", sampling.temperature);
    }
    if let Some(decoder) = &decoder {
        println!("prompt ({} tokens): {:?}", prompt.len(), decoder.decode(prompt));
    }
    let read_token = |graph: &mut DecodeGraph<'_>| -> Result<u32> {
        let bytes = graph.read(Buffer::Header("token"))?;
        Ok(u32::from_le_bytes(bytes[..4].try_into()?))
    };
    // One replay on the last token of `history`, which the header already holds.
    let mut step = |reader: &mut PleReader, graph: &mut DecodeGraph<'_>, history: &[u32]| -> Result<()> {
        hash.rows(history, &mut rows)?;
        reader.gather(table, checkpoint, &rows, &mut packed)?;
        graph.write_ple_rows(&packed)?;
        // Position starts at zero and exactly one replay runs for each checked input position after the
        // chunks'. The token is either validated above or produced by the vocabulary-bounded sampler.
        unsafe { graph.replay() }
    };
    // Ends with the first output token on the host, which a disk-backed PLE table needs there anyway.
    let first = if let Some(chunk) = memory.chunk() {
        let t = std::time::Instant::now();
        let mut runner = ChunkRunner::new(&engine, &manifest, &program, &bound, &memory, graph.device(), chunk)?;
        if ple == PleMode::Resident {
            runner.read_rows_on_device(&memory, graph.device(), &hash)?;
        }
        engine.stream().synchronize()?;
        drop(admission);
        println!("load: prompt chunk memory and shared-expert copies in {:.1} s; MemAvailable {}", t.elapsed().as_secs_f64(),
            sparkforge::weights::mem_available().map_or("unknown".into(), |a| format!("{:.1} GiB", gib(a))));
        // What the PLE part of a time to first token is.
        let on_device = runner.rows_on_device();
        // Resident, the rows are copied on the GPU inside the chunks, so no separate time is measured for them.
        let rows_part = |read: f64, cache: &str| if on_device {
            "PLE rows copied on the GPU inside the chunk time".to_string()
        } else {
            format!("{:.1} ms reading PLE rows{cache}", read * 1e3)
        };
        let mut ids = Vec::new();
        // One prompt from an empty state: its first output token, the time to it and the part of that
        // spent reading PLE rows. The reads of chunks after the first run beside the GPU.
        let mut ingest = |tokens: &[u32]| -> Result<(u32, f64, f64)> {
            // SAFETY: the decode graph is lent to the runner, so nothing else uses its memory.
            unsafe { runner.clear() }?;
            for (name, bytes) in header(tokens.len())? {
                runner.write_header(name, &bytes)?;
            }
            engine.stream().synchronize()?;
            let (t, mut read) = (std::time::Instant::now(), 0.0);
            // SAFETY: as above, and the state was just cleared.
            unsafe {
                runner.ingest(tokens, |range, out| {
                    let t = std::time::Instant::now();
                    hash.chunk_rows(tokens, range, &mut ids)?;
                    reader.gather(table, checkpoint, &ids, out)?;
                    read += t.elapsed().as_secs_f64();
                    Ok(())
                })
            }?;
            Ok((runner.token()?, t.elapsed().as_secs_f64(), read))
        };
        let tokens = chunk.tokens();
        // Before the benchmark, so that this read of its PLE rows is as cold as the page cache is.
        let mut result = ingest(prompt)?;
        println!("Flash Next: {:.1} ms to first token ({} prompt tokens in chunks of up to {tokens}, {:.0} tok/s; PLE table {where_ple}; {})",
            result.1 * 1e3, prompt.len(), prompt.len() as f64 / result.1, rows_part(result.2, ""));
        for &l in bench_prefill {
            let repeated: Vec<u32> = prompt.iter().copied().cycle().take(l).collect();
            ingest(&repeated)?;
            let (mut secs, mut read) = (0.0, 0.0);
            for _ in 0..BENCH_PREFILLS {
                let (_, s, r) = ingest(&repeated)?;
                (secs, read) = (secs + s / BENCH_PREFILLS as f64, read + r / BENCH_PREFILLS as f64);
            }
            println!("prefill {l} tokens: {:.1} ms to the first token, {:.0} tok/s (PLE table {where_ple}; {}; chunks of up to {tokens}, mean of {BENCH_PREFILLS} after a warm-up)",
                secs * 1e3, l as f64 / secs, rows_part(read, " from the page cache"));
        }
        if !bench_prefill.is_empty() {
            // Decode continues from the prompt's own state.
            result = ingest(prompt)?;
        }
        result.0
    } else {
        drop(admission);
        for (name, bytes) in header(prompt.len())? {
            graph.write_header(name, &bytes)?;
        }
        let t = std::time::Instant::now();
        for (i, token) in prompt.iter().enumerate() {
            graph.write_header("token", &token.to_le_bytes())?;
            step(&mut reader, &mut graph, &prompt[..=i])?;
        }
        let first = read_token(&mut graph)?;
        println!("Flash Next: {:.1} ms to first token ({} prompt tokens, token-by-token)", t.elapsed().as_secs_f64() * 1e3, prompt.len());
        first
    };
    let decode_start = std::time::Instant::now();
    let mut history = prompt.to_vec();
    let mut output = vec![first];
    for _ in 1..steps {
        let current = *output.last().expect("there is a first token");
        history.push(current);
        step(&mut reader, &mut graph, &history)?;
        output.push(read_token(&mut graph)?);
    }
    let duration = decode_start.elapsed().as_secs_f64();
    if steps > 1 {
        println!("decode: {:.2} tok/s ({} replays, {:.2} tok/s planner ceiling)",
            (steps - 1) as f64 / duration, steps - 1, plan.budget.decode_tok_s_ceiling);
    }
    println!("output ids: {output:?}");
    if let Some(decoder) = &decoder {
        println!("output: {:?}", decoder.decode(&output));
    }
    Ok(())
}

/// `generate --serve-steps`: loads a dense BF16 checkpoint as `generate` does, with a KV cache of
/// `capacity` positions (`serve::capacity`), captures the step graph, then answers step requests on stdin until it
/// closes (`sparkforge::serve`). Only answers go to stdout. A Flash Next checkpoint is served by
/// `serve_flash_next_steps`.
#[cfg(feature = "cuda")]
fn serve_steps(dir: &std::path::Path, capacity: Option<usize>, cuda_include: &str, storage: Option<Storage>) -> Result<()> {
    use sparkforge::forward::{prefill_bytes, runtime_bytes, Kernels, PrefillKernels, Runtime};
    let (spec, ck) = open_checkpoint(dir)?;
    if spec.hybrid.is_some() {
        return serve_flash_next_steps(&spec, &ck, capacity, cuda_include, storage.unwrap_or(Storage::Auto).into());
    }
    // Dense BF16 runs as the checkpoint stores it: no option or an explicit `checkpoint` (accepted
    // before `auto` existed) runs it, a packing storage does not.
    anyhow::ensure!(matches!(storage, None | Some(Storage::Checkpoint)),
        "--bf16-storage bf12 and auto apply to Flash Next decode; omit the option or pass checkpoint for a dense model");
    sparkforge::reference::require_dense(&spec)?;
    let p = checkpoint_plan(&spec);
    let m = &p.model;
    let capacity = sparkforge::serve::capacity(capacity, m.max_pos as usize)?;
    let g = codegen::generate(&p);
    let b = sparkforge::weights::bind(&ck, m)?;
    let splits = p.attn.splits as usize;
    let planned = p.gemm.iter().find(|t| t.linear == "qkv_proj").map_or(2048, |t| t.m as usize);
    let chunk = planned.min(capacity);
    let rbytes = runtime_bytes(m, splits, capacity) + prefill_bytes(m, chunk);
    let admission = sparkforge::weights::admit_runtime(&ck, &b, rbytes)?;
    let e = sparkforge::runtime::Engine::load(&g, cuda_include)?;
    unsafe { e.ctx().disable_event_tracking() };
    // The legacy default stream cannot be captured into a graph.
    let s = e.ctx().new_stream()?;
    let dd = sparkforge::device_weights::upload_dense(&s, &ck, &b, m, &admission, rbytes)?;
    let mut rt = Runtime::new(&s, Kernels::new(&p, &g, &e)?, m, &dd, capacity)?;
    rt.enable_prefill(PrefillKernels::new(&p, &g, &e)?, chunk)?;
    s.synchronize()?;
    drop(admission);
    rt.capture()?;
    eprintln!("serve-steps: {}, {} layers, loaded {:.2} GiB in {:.1} s; KV cache {capacity} positions, prefill chunks of {chunk}; reading requests on stdin",
        m.arch, m.layers, gib(dd.bytes_copied), dd.load_secs);
    sparkforge::serve::serve(sparkforge::serve::Dense::new(&mut rt, m), std::io::stdin().lock(), std::io::stdout().lock())
}

/// `generate --serve-steps` for Flash Next: the decode graph `generate` runs, one forced token per
/// replay (`engine::steps`). A prefill goes through the same graph, token by token.
#[cfg(feature = "cuda")]
fn serve_flash_next_steps(
    spec: &ModelSpec, checkpoint: &sparkforge::weights::Checkpoint, capacity: Option<usize>, cuda_include: &str, storage: plan::Bf16Storage,
) -> Result<()> {
    use sparkforge::engine::{graph::DecodeGraph, memory::DecodeMemory, prefill::CHUNK_TOKENS, program::DecodeProgram, steps::FlashNextSteps};
    use sparkforge::load_plan::{PleMode, PleReader};
    let capacity = sparkforge::serve::capacity(capacity, spec.max_pos as usize)?;
    let ctx = u32::try_from(capacity)?;
    let plan = plan::build_stored(spec, &GB10, &plan::PlanOpts { prefill_tokens: CHUNK_TOKENS, ctx, verify_rows: vec![], mtp: None }, storage)?;
    for note in plan.notes.iter().filter(|n| n.starts_with("BF16 storage")) {
        eprintln!("{note}");
    }
    let manifest = codegen::generate(&plan);
    let program = DecodeProgram::from_resolved_plan(&plan)?;
    let bound = program.bind(&manifest)?;
    bound.require_complete()?;
    let memory = DecodeMemory::prepare(&program, &bound, checkpoint, PleMode::Disk, ctx, 1, None)?;
    let reader = PleReader::with_threads(PleReader::MAX_DEPTH, 1)?;
    let admission = memory.admit()?;
    let engine = sparkforge::runtime::Engine::load(&manifest, cuda_include)?;
    // SAFETY: everything below runs on the engine's one new stream.
    unsafe { engine.ctx().disable_event_tracking() };
    let engine = engine.on_new_stream()?;
    let stream = engine.stream().clone();
    let device = memory.allocate(&stream, checkpoint, &admission)?;
    drop(admission);
    let load_secs = device.weights.load_secs;
    // SAFETY: the binder and arena use the same manifest, exact checkpoint and address layout.
    let graph = unsafe { DecodeGraph::capture(&engine, stream, &bound, &memory, device, true)? };
    eprintln!("serve-steps: {}, {} layers, weights copied in {load_secs:.1} s; {capacity} positions, PDL on {} of {} launches; reading requests on stdin",
        spec.arch, spec.layers, graph.programmatic_edges(), bound.launches.len());
    let steps = FlashNextSteps::new(graph, &bound, spec, checkpoint, reader)?;
    sparkforge::serve::serve(steps, std::io::stdin().lock(), std::io::stdout().lock())
}

/// `generate`'s speculation options, decided against the checkpoint by `speculation::choose`.
#[cfg(feature = "cuda")]
struct Speculate {
    /// The option that asks for it.
    drafting: Option<&'static str>,
    mtp: Option<u32>,
    index_share: Option<bool>,
    draft_head: Option<bool>,
    drafter: Option<PathBuf>,
    drafts: Option<sparkforge::speculation::Drafts>,
    block: Option<u32>,
    ple: sparkforge::load_plan::PleMode,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn generate(dir: &std::path::Path, prompt: &[u32], steps: usize, check: usize, tokenizer: Option<&std::path::Path>, bench_ctx: &[usize], bench_prefill: &[usize], token_by_token: bool, hc_exact: bool, repeatable: bool, cuda_include: &str, sampling: Sampling, json: Option<&std::path::Path>, pdl: bool, storage: plan::Bf16Storage, speculate: Speculate) -> Result<()> {
    use sparkforge::forward::{prefill_bytes, runtime_bytes, Kernels, PrefillKernels, Runtime};
    use sparkforge::reference::{decode_step, CheckpointWeights, KvCache};
    use sparkforge::verify::{bf2f, max_err_scaled, TOL};
    // A report path naming an input fails before the run (codex-review fp:9a0be9d4c215).
    let inputs: Vec<&std::path::Path> = [dir].into_iter().chain(tokenizer).chain(speculate.drafter.as_deref()).collect();
    if let Some(path) = json {
        sparkforge::results::refuse_input(path, &inputs)?;
    }
    // Before the checkpoint is opened, and whether or not speculation then runs.
    sparkforge::speculation::refuse_benchmarks(speculate.drafting, check, bench_ctx, bench_prefill)?;
    let opened = std::time::Instant::now();
    let (spec, ck) = open_checkpoint(dir)?;
    // Before any weight is read, so a refusal costs nothing (spec speculative-decoding).
    let drafter = speculate.drafter.as_deref().map(sparkforge::drafter::weights::DrafterCheckpoint::open).transpose()?;
    let decode = match &drafter {
        Some(drafter) => {
            anyhow::ensure!(speculate.index_share.is_none(), "--mtp-index-share applies with --mtp");
            sparkforge::speculation::choose_block(&spec, &drafter.spec, speculate.drafts, speculate.block, speculate.draft_head, speculate.ple)?
        }
        None => sparkforge::speculation::choose(&spec, speculate.mtp, speculate.index_share, speculate.draft_head, speculate.ple)?,
    };
    match decode {
        sparkforge::speculation::Decode::Plain { reason: Some(reason) } => eprintln!("{reason}"),
        sparkforge::speculation::Decode::Plain { reason: None } => {}
        sparkforge::speculation::Decode::Mtp { drafts, index_share, draft_head } => {
            return speculate_flash_next(&spec, &ck, opened.elapsed().as_secs_f64(), prompt, steps, tokenizer, token_by_token, hc_exact, repeatable, cuda_include, sampling, pdl, storage,
                drafts, index_share, draft_head, json.map(|p| (p, inputs.as_slice())));
        }
        sparkforge::speculation::Decode::Block { shape, auto, draft_head } => {
            let drafter = drafter.as_ref().expect("a block is chosen for an open drafter");
            return draft_flash_next(&spec, &ck, opened.elapsed().as_secs_f64(), prompt, steps, tokenizer, token_by_token, hc_exact, repeatable, cuda_include, sampling, pdl, storage,
                drafter, shape, auto, draft_head, json.map(|p| (p, inputs.as_slice())));
        }
    }
    if spec.hybrid.is_some() {
        anyhow::ensure!(check == 0 && bench_ctx.is_empty(),
            "Flash Next generation currently supports text decode without reference checks or context sweeps");
        let open_secs = opened.elapsed().as_secs_f64();
        return generate_flash_next(&spec, &ck, open_secs, prompt, steps, tokenizer, bench_prefill, token_by_token, hc_exact, repeatable, cuda_include, sampling, pdl, storage, speculate.ple);
    }
    anyhow::ensure!(speculate.ple == sparkforge::load_plan::PleMode::Disk, "--ple resident applies to Flash Next checkpoints, which have a PLE table");
    anyhow::ensure!(pdl, "--no-pdl applies to Flash Next decode graphs");
    anyhow::ensure!(!token_by_token, "--token-by-token applies to Flash Next prompts");
    anyhow::ensure!(!hc_exact, "--hc-exact applies to Flash Next prompts");
    anyhow::ensure!(!repeatable, "--repeatable applies to Flash Next prompts");
    // The dense runtime has no eligible linear: say so, as the plan does, and run as stored.
    for note in plan::build_stored(&spec, &GB10, &plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: vec![], mtp: None }, storage)?.notes.iter().filter(|n| n.starts_with("BF16 storage")) {
        println!("{note}");
    }
    anyhow::ensure!(sampling.temperature == 0.0, "temperature sampling requires a Flash Next checkpoint");
    sparkforge::reference::require_dense(&spec)?;
    let p = checkpoint_plan(&spec);
    let m = &p.model;
    let g = codegen::generate(&p);
    let b = sparkforge::weights::bind(&ck, m)?;
    let dec = tokenizer.map(sparkforge::tokenizer::Decoder::from_file).transpose()?;
    anyhow::ensure!(!prompt.is_empty() && steps > 0, "need a prompt and at least one step");
    anyhow::ensure!(prompt.iter().all(|&t| t < m.vocab), "a prompt token is past the vocabulary of {}", m.vocab);
    anyhow::ensure!(bench_prefill.iter().all(|&l| l >= 1), "a prefill length of 0");
    // The prefill predicts the first output token, so `steps` tokens take steps - 1 graph replays,
    // at positions prompt..prompt + steps - 1.
    let replays = prompt.len() + steps - 1;
    let bench_cap = bench_ctx.iter().map(|&c| c + 2 + BENCH_STEPS).chain(bench_prefill.iter().copied()).max().unwrap_or(0);
    let capacity = replays.max(bench_cap);
    anyhow::ensure!(capacity <= m.max_pos as usize, "{capacity} positions exceed max_position_embeddings {}", m.max_pos);
    let splits = p.attn.splits as usize;
    // Prefill chunks of the planned prompt length (the GEMM tiles' M), or less for shorter prompts.
    let planned = p.gemm.iter().find(|t| t.linear == "qkv_proj").map_or(2048, |t| t.m as usize);
    let chunk = planned.min(bench_prefill.iter().copied().chain([prompt.len()]).max().unwrap_or(1));
    // The host reference cache `--check` keeps for the whole prompt shares the same unified memory.
    let check = check.min(steps);
    let ref_bytes = sparkforge::reference::check_cache_bytes(m, prompt.len(), check);
    let rbytes = runtime_bytes(m, splits, capacity) + prefill_bytes(m, chunk) + ref_bytes;
    // Before any CUDA call: every tensor plus the KV caches, activations and reference cache.
    let admission = sparkforge::weights::admit_runtime(&ck, &b, rbytes)?;
    let e = sparkforge::runtime::Engine::load(&g, cuda_include)?;
    unsafe { e.ctx().disable_event_tracking() };
    // The legacy default stream cannot be captured into a graph.
    let s = e.ctx().new_stream()?;
    let dd = sparkforge::device_weights::upload_dense(&s, &ck, &b, m, &admission, rbytes)?;
    let mut rt = Runtime::new(&s, Kernels::new(&p, &g, &e)?, m, &dd, capacity)?;
    rt.enable_prefill(PrefillKernels::new(&p, &g, &e)?, chunk)?;
    // Allocated, and made resident, while admission still holds the lock it was counted under.
    let mut host_cache = KvCache::new(m, m.layers as usize, if check > 0 { prompt.len() + check } else { 1 });
    host_cache.make_resident();
    s.synchronize()?;
    let mem_after = sparkforge::weights::mem_available();
    drop(admission);
    println!("{}: {} layers, loaded {:.2} GiB in {:.1} s; KV cache {} positions ({:.2} GiB); MemAvailable {:.1} GiB before, {} after",
        m.arch, m.layers, gib(dd.bytes_copied), dd.load_secs, capacity, gib(2 * m.layers as u64 * capacity as u64 * m.kv_dim() as u64 * 2),
        gib(dd.mem_available_before), mem_after.map_or("-".into(), |v| format!("{:.1} GiB", gib(v))));
    rt.capture()?;
    if check > 0 {
        println!("reference KV cache for --check: {:.1} MiB on the host, counted in admission", ref_bytes as f64 / (1u64 << 20) as f64);
    }
    if let Some(d) = &dec {
        println!("prompt ({} tokens): {:?}", prompt.len(), d.decode(prompt));
        let unknown = d.unknown(prompt);
        if !unknown.is_empty() {
            println!("warning: the tokenizer does not define prompt ids {unknown:?} (shown as <unknown token ID>); is it this model's?");
        }
    }
    // The CPU reference streams the weights from the checkpoint; it runs every prompt position to
    // build its KV cache, and its logits are compared with the prefill's and then with the next
    // `check - 1` steps'.
    let cw = CheckpointWeights { ck: &ck, b: &b, m };
    // `max_err_scaled` maps a NaN or infinite difference to infinity, so `max` here never drops a
    // non-finite error and the tolerance check below fails on one.
    let (mut worst, mut agree) = (0f64, 0usize);
    // Compares the GPU's logits and greedy token from the step at `pos` with the reference's
    // logits `r` there.
    let mut compare = |rt: &Runtime, pos: usize, r: &[f64]| -> Result<()> {
        let got: Vec<f32> = rt.logits()?.iter().map(|&v| bf2f(v)).collect();
        let err = max_err_scaled(&got, r);
        let ref_top = r.iter().enumerate().fold((0, f64::NEG_INFINITY), |a, (i, &v)| if v > a.1 { (i, v) } else { a }).0;
        let gpu_top = rt.tokens(pos, pos + 1)?[0] as usize;
        agree += (gpu_top == ref_top) as usize;
        worst = worst.max(err);
        println!("check position {pos}: logits error {err:.2e} (tolerance {TOL:.4}), greedy token {gpu_top}, reference argmax {ref_top}");
        Ok(())
    };
    // The prompt in one prefill pass; it ends with the first output token's argmax.
    let t_prompt = std::time::Instant::now();
    rt.prefill(prompt, 0)?;
    s.synchronize()?;
    let ttft = t_prompt.elapsed().as_secs_f64();
    let first = prompt.len();
    if check > 0 {
        let mut last = vec![];
        for (pos, &token) in prompt.iter().enumerate() {
            last = decode_step(m, &cw, &mut host_cache, token as usize, pos)?.logits;
        }
        compare(&rt, first - 1, &last)?;
    }
    // Generation: the graph carries the token and position from step to step on the device. Steps
    // still to be checked run first, one at a time.
    let mut pos = first;
    while pos < replays && pos < first - 1 + check {
        let token = rt.tokens(pos - 1, pos)?[0];
        rt.step()?;
        let r = decode_step(m, &cw, &mut host_cache, token as usize, pos)?;
        compare(&rt, pos, &r.logits)?;
        pos += 1;
    }
    let timed = replays - pos;
    let t0 = std::time::Instant::now();
    for _ in 0..timed {
        rt.step()?;
    }
    s.synchronize()?;
    let gen_secs = t0.elapsed().as_secs_f64();
    // The token predicted at position p is out[p]: the prefill gives the first one.
    let out = rt.tokens(first - 1, replays)?;
    println!("prefill: {first} tokens in chunks of {chunk}, {:.1} ms to the first token ({:.0} tok/s)", ttft * 1e3, first as f64 / ttft);
    if timed > 0 {
        println!("generated {timed} tokens in {:.3} s: {:.2} ms/token, {:.1} tok/s (graph replays at positions {pos}..{replays}; the first output token came from the prefill)",
            gen_secs, gen_secs * 1e3 / timed as f64, timed as f64 / gen_secs);
    }
    println!("output ids: {out:?}");
    if let Some(d) = &dec {
        println!("output: {:?}", d.decode(&out));
        let unknown = d.unknown(&out);
        if !unknown.is_empty() {
            println!("warning: the tokenizer does not define output ids {unknown:?} (shown as <unknown token ID>); is it this model's?");
        }
    }
    if check > 0 {
        println!("checked {check} position(s) against the CPU reference: worst logits error {worst:.2e}, greedy token matches the reference argmax in {agree}/{check}");
    }
    // Prefill timing: the prompt repeated to each length, from a zeroed cache, to the first token.
    for &l in bench_prefill {
        let toks: Vec<u32> = prompt.iter().copied().cycle().take(l).collect();
        let mut run = || -> Result<f64> {
            rt.clear_cache()?;
            s.synchronize()?;
            let t = std::time::Instant::now();
            rt.prefill(&toks, 0)?;
            s.synchronize()?;
            Ok(t.elapsed().as_secs_f64())
        };
        run()?;
        let secs = (0..BENCH_PREFILLS).map(|_| run()).sum::<Result<f64>>()? / BENCH_PREFILLS as f64;
        println!("prefill {l} tokens: {:.1} ms to the first token, {:.0} tok/s (chunks of {chunk}, mean of {BENCH_PREFILLS} after a warm-up)", secs * 1e3, l as f64 / secs);
    }
    // Timing at a context length: the attention span is what matters, not the values in it, so
    // each measurement starts from a zeroed cache (a synthetic prefix) and the same input token,
    // whatever was measured before it.
    let mut timed = Vec::new();
    for &c in bench_ctx {
        anyhow::ensure!(c >= 1, "a context length of 0");
        // From a zeroed cache at position c, two untimed warm-up steps.
        let start = |rt: &mut Runtime| -> Result<()> {
            rt.clear_cache()?;
            rt.set(c, prompt[prompt.len() - 1] as usize)?;
            rt.step()?;
            rt.step()?;
            Ok(s.synchronize()?)
        };
        start(&mut rt)?;
        // The wall clock around the replays gives the mean the text reports; nothing else runs in it.
        let t0 = std::time::Instant::now();
        for _ in 0..BENCH_STEPS {
            rt.step()?;
        }
        s.synchronize()?;
        let ms = t0.elapsed().as_secs_f64() * 1e3 / BENCH_STEPS as f64;
        // Per-step times only for the JSON report, from a second pass over the same positions with
        // an event after each replay (no host sync between steps), so they never touch `ms`.
        let step_ms = if json.is_some() {
            start(&mut rt)?;
            let mut events = vec![s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?];
            for _ in 0..BENCH_STEPS {
                rt.step()?;
                events.push(s.record_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))?);
            }
            s.synchronize()?;
            events.windows(2).map(|w| w[0].elapsed_ms(&w[1]).map(f64::from)).collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        // The timed steps are at positions c + 2 .. c + 2 + BENCH_STEPS, after the two warm-ups.
        let (from, to) = (c + 2, c + 2 + BENCH_STEPS);
        let ceiling = plan::decode_ceiling_over(&spec, &GB10, 2048, from, to);
        println!("ctx {c}: {ms:.2} ms/token, {:.1} tok/s (planner ceiling {ceiling:.1} over the same positions), {BENCH_STEPS} graph replays at positions {from}..{to} over a zeroed prefix",
            1e3 / ms);
        timed.push(sparkforge::results::BenchContext::new(c, [from, to], step_ms, ms, ceiling));
    }
    // Written before the tolerance check below, with the check's outcome in it, so a report from
    // a run that fails the check says so.
    if let Some(path) = json {
        let env = sparkforge::runtime::cuda_env(s.context());
        let check = sparkforge::results::Check::new(check, worst, TOL, agree);
        sparkforge::results::write_json(path, &inputs, &sparkforge::results::BenchReport { check, contexts: timed, env })?;
    }
    anyhow::ensure!(worst < TOL, "logits differ from the CPU reference by {worst:.2e}, above tolerance {TOL:.4}");
    Ok(())
}

#[derive(clap::Args)]
struct Common {
    /// Path to a Hugging Face config.json
    config: PathBuf,
    #[arg(long, value_enum, default_value = "auto")]
    format: Fmt,
    /// Prompt length used to size prefill GEMM tiles
    #[arg(long, default_value_t = 2048)]
    prefill_tokens: u32,
    /// Context length used for KV budget and attention split choice
    #[arg(long, default_value_t = 32768)]
    ctx: u32,
    /// Checkpoint directory whose tensor names resolve the per-module formats (otherwise formats
    /// are matched by path from config.json alone)
    #[arg(long)]
    checkpoint: Option<PathBuf>,
    /// How BF16 decode matrices are held in GPU memory. `auto` packs lm_head and the
    /// HyperConnection down matrices of a hybrid model into lossless 12-bit rows where a 12-bit
    /// kernel takes them (the same output bits, three quarters of the bytes read per token)
    #[arg(long, value_enum, default_value = "auto")]
    bf16_storage: Storage,
    /// Flash Next: run the prompt's HyperConnection combine and down product in two kernels, which
    /// round where decode does. The default does both in one pass over the streams: faster, with the
    /// norm factor applied after a BF16 rounding
    #[arg(long)]
    hc_exact: bool,
    /// Verify widths to plan, generate and check width variants for: comma-separated activation-row
    /// counts M in 2..8, the rows one speculative verify launch computes (k drafts + 1)
    #[arg(long, value_delimiter = ',')]
    verify_rows: Vec<u32>,
    /// Plan the model's MTP layer for K drafts per speculative round (1..4): its decode ops, its
    /// widths, and the verify width K + 1, so `emit` and `verify` generate and check its kernels
    #[arg(long, value_name = "K")]
    mtp: Option<u32>,
    /// Also plan a 4-bit (NVFP4) copy of lm_head for draft kernels, at one row and at each
    /// --verify-rows width. The full lm_head still scores every emitted token
    #[arg(long)]
    draft_head: bool,
}

fn build(c: &Common) -> Result<plan::Plan> {
    Ok(build_allowing_gaps(c, &std::fs::read_to_string(&c.config)?, false)?.0)
}

/// The plan for `c` from `text` (the contents of `c.config`), and with `allow_gaps` the gaps it was
/// planned around (`verify --allow-gaps`).
fn build_allowing_gaps(c: &Common, text: &str, allow_gaps: bool) -> Result<(plan::Plan, Option<sparkforge::gaps::AllowGaps>)> {
    let fmt = match c.format {
        Fmt::Auto => None,
        Fmt::Bf16 => Some(WeightFormat::Bf16),
        Fmt::W4a16 => Some(WeightFormat::W4A16 { group: 128 }),
        Fmt::Nvfp4 => Some(WeightFormat::Nvfp4),
    };
    let (spec, allowed) = match (&c.checkpoint, allow_gaps) {
        (Some(dir), true) => {
            let (s, a) = sparkforge::weights::spec_from_checkpoint_allowing_gaps(&sparkforge::weights::resolve_checkpoint_dir(dir)?, fmt, Some(text))?;
            (s, Some(a))
        }
        (Some(dir), false) => (sparkforge::weights::spec_from_checkpoint(&sparkforge::weights::resolve_checkpoint_dir(dir)?, fmt, Some(text))?, None),
        (None, true) => {
            let (s, a) = sparkforge::gaps::spec_allowing_gaps(text, fmt)?;
            (s, Some(a))
        }
        (None, false) => (ModelSpec::from_json(text, fmt)?, None),
    };
    let p = plan::build_stored(&spec, &GB10, &plan::PlanOpts { prefill_tokens: c.prefill_tokens, ctx: c.ctx, verify_rows: c.verify_rows.clone(), mtp: c.mtp }, c.bf16_storage.into())?;
    let p = if c.hc_exact { p.with_hc_exact()? } else { p };
    Ok((if c.draft_head { p.with_draft_head(&c.verify_rows)? } else { p }, allowed))
}

/// The grouped W4A4 prefill plan's lines of `sparkforge plan` (none without one).
/// The prefill plans every kind of model can have: the MXFP8 GEMMs, then the MoE layer's.
fn print_moe_prefill(p: &plan::Plan) {
    for t in &p.mx8_gemm { println!("  {:<16} M={:<5} N={:<6} K={:<6} MXFP8 tile {}x{}x{} stages {} warps {} smem {:>6} ctas/SM {} L2 group {}", t.linear, t.m, t.n, t.k, t.bm, t.bn, t.bk, t.stages, t.warps, t.smem_bytes, t.ctas_per_sm, t.group_n); }
    if let Some(i) = &p.input_prefill {
        println!("\nInput stages at prefill (token embedding, PLE rows, projections and gated convolution; chunks of up to {} tokens):", i.tokens);
        for t in [&i.key, &i.value] {
            println!("  {:<24} M={:<5} N={:<6} K={:<6} tile {}x{}x{} stages {} warps {} smem {:>6} L2 group {}", format!("gemm_{}", t.linear),
                t.m, t.n, t.k, t.bm, t.bn, t.bk, t.stages, t.warps, t.smem_bytes, t.group_n);
        }
        println!("  ple_prefill_apply: {} blocks, {} per stream and position residue", i.apply_blocks, i.apply_blocks / (i.streams * i.dilation));
    }
    if let Some(x) = &p.hc_prefill {
        println!("\nHyperConnection mixers at prefill (combine and norm factors, down, up with the gated mean; chunks of up to {} tokens{}):", x.tokens,
            if x.unpack { "; 12-bit down weights unpacked once per mixer" } else if x.repack() { "; down weights reordered once per mixer" } else { "" });
        for (name, t, n, k) in [(if x.one_pass { codegen::HC_PREFILL_ONE_PASS_KERNEL } else { "hc_prefill_down" }, &x.down, x.lowrank + x.streams, x.streams * x.hidden), ("hc_prefill_up", &x.up, x.streams * x.hidden, x.lowrank)] {
            println!("  {name:<24} M={:<5} N={n:<6} K={k:<6} {} tokens a block, K {} stages {} smem {:>6} blocks/SM {}", x.tokens, t.tokens, t.k, t.stages, t.smem_bytes, t.blocks_per_sm);
        }
    }
    if let Some(x) = &p.qsa_prefill {
        println!("\nQSA at prefill (K/V and index prep, top {} groups a token, gated attention; chunks of up to {} tokens, {} tokens a block):", x.group_budget, x.tokens, plan::QSA_PREFILL_TOKENS);
        println!("  qsa_prefill_select       threads {} smem {:>6} blocks/SM 1", x.select_threads, x.select_smem_bytes);
        println!("  qsa_prefill_attention    threads {} smem {:>6} blocks/SM {}, one block per K/V head", x.attention_threads, x.attention_smem_bytes, x.attention_blocks_per_sm);
    }
    if let Some(d) = &p.gdn_prefill {
        println!("\nGated DeltaNet at prefill (conv1d, norms, gates, delta rule and output norm; chunks of up to {} tokens):", d.tokens);
        println!("  gdn_prefill: {} blocks (one per value head), {} state and {} preparation warps, {} tokens a step, smem {} B, conv tail {} B",
            d.ctas, d.state_warps, d.prep_warps, d.block_tokens, d.smem_bytes, d.conv_state_bytes);
    }
    let Some(g) = &p.moe_prefill else { return };
    println!("\nGrouped W4A4 prefill of the routed experts (mma.sync kind::mxf4nvf4, chunks of up to {} tokens):", g.tokens);
    let fits = |blocks: u32| format!("blocks/SM {blocks} (smem <= {})", plan::smem_for_blocks_per_sm(blocks, &p.target));
    println!("  {:<22} N={:<6} K={:<6} tile {}x{}x{} stages {} warps {} smem {:>6} {}  M-tiles <= {}", "gemm_moe_gate_up_fp4",
        2 * g.inter, g.hidden, g.bm, g.bn * g.gate_up_pairs, g.bk, g.gate_up_stages, g.warps * g.gate_up_pairs, g.gate_up_smem,
        fits(g.gate_up_blocks_per_sm()), g.max_tiles);
    println!("  {:<22} N={:<6} K={:<6} tile {}x{}x{} stages {} warps {} smem {:>6} {}  M-tiles <= {}  N group G={} ({} of {} N-tiles), activations {}", "gemm_moe_down_fp4",
        g.hidden, g.inter, g.down_rows(), g.bn, g.bk, g.down_stages, g.warps, g.down_smem, fits(plan::MOE_PREFILL_BLOCKS_PER_SM), g.max_tiles, g.down_group,
        g.down_group, g.hidden / g.bn, if g.down_stationary { "stationary" } else { "streamed" });
    let Some(l) = &p.moe_layer_prefill else { return };
    let s = &l.scratch;
    println!("\nMoE layer at prefill (router, top-k, device route table, MXFP8 shared expert; scratch {} B for {} tokens):", s.total(), l.tokens);
    let (r, gu, dn) = (&l.router, &l.shared_gate_up, &l.shared_down);
    for (name, [m, n, k, bm, bn, bk, stages, warps, smem, group], types) in [
        (&r.linear, [r.m, r.n, r.k, r.bm, r.bn, r.bk, r.stages, r.warps, r.smem_bytes, r.group_n], "bf16, f32 logits"),
        (&gu.linear, [gu.m, gu.n, gu.k, gu.bm, gu.bn, gu.bk, gu.stages, gu.warps, gu.smem_bytes, gu.group_n], "mxfp8"),
        (&dn.linear, [dn.m, dn.n, dn.k, dn.bm, dn.bn, dn.bk, dn.stages, dn.warps, dn.smem_bytes, dn.group_n], "mxfp8"),
    ] {
        println!("  {:<24} M={m:<5} N={n:<6} K={k:<6} tile {bm}x{bn}x{bk} stages {stages} warps {warps} smem {smem:>6} L2 group {group}  {types}", format!("gemm_{name}"));
    }
    println!("  routing: {} blocks of {} tokens, {} per-block expert counts, route table for <= {} M-tiles", l.route_blocks, l.route_block,
        u64::from(l.route_blocks) * u64::from(l.experts), l.max_tiles);
    println!("  scratch B: logits {} ids {} weights {} counts {} route table {} shared gates {} quantized {}", s.logits, s.ids, s.weights, s.counts,
        s.row_token + s.row_weight + s.slot_row + s.tiles + s.tile_count, s.shared_gates,
        s.shared_x_values + s.shared_x_scales + s.shared_act_values + s.shared_act_scales);
}

fn print_plan(p: &plan::Plan) {
    let m = &p.model;
    println!("== {} on {} ({}) ==", m.arch, p.target.name, p.target.arch);
    println!("hidden {}  layers {}  heads {}/{} kv (group {})  head_dim {}  vocab {}  weights {:?}",
        m.hidden, m.layers, m.heads, m.kv_heads, m.gqa_group(), m.head_dim, m.vocab, m.weights);
    if let Some(e) = &m.moe { println!("MoE: {} experts, top-{}, expert_inter {}, shared {}", e.num_experts, e.experts_per_tok, e.expert_intermediate, e.shared_intermediate); }
    if !m.formats.is_empty() { println!("mixed precision: {} quantized modules, everything else {:?}", m.formats.modules.len(), m.weights); }
    let b = &p.budget;
    println!("\nMemory: weights {:.1} GiB + KV/state {:.1} GiB @ {} ctx -> fits: {} (max ctx ~{})", b.weight_gib, b.kv_gib_at_ctx, b.ctx, b.fits, b.max_ctx_that_fits);
    println!("Decode roofline: {:.3} GB/token{} -> ceiling {:.1} tok/s at {:.0} GB/s effective",
        b.decode_bytes_per_token_gb, b.decode_bytes_per_token_ctx_free_gb.map_or(String::new(), |c| format!(" ({c:.3} GB context-free)")),
        b.decode_tok_s_ceiling, p.target.dram_bw_effective_gbs);
    if m.hybrid.is_some() {
        println!("\nDecode ops ({} distinct):", p.ops.len());
        for o in &p.ops {
            println!("  {:<28} {:<11} x{:<3} {:<42} {:>9.1} MB/token{}", o.name, o.kind, o.per_token, o.shape, o.bytes_per_token / 1e6,
                o.format.map_or(String::new(), |f| format!("  {f:?}")));
        }
        println!("\nContext-free bytes per token by group:");
        for (g, bytes) in plan::bytes_by_group(p) { println!("  {:<18} {:>9.1} MB", g, bytes / 1e6); }
        print_moe_prefill(p);
        for n in &p.notes { println!("note: {n}"); }
        return;
    }
    println!("\nDecode GEMV (memory-bound):");
    for g in &p.gemv {
        match &g.fp4 {
            None => println!("  {:<16} N={:<6} K={:<6} {}warps/blk {} rows/warp {} grid {:<5} ~{:.1} us", g.linear, g.n, g.k,
                if g.mxfp8 { "MXFP8 " } else { "" }, g.warps_per_block, g.rows_per_warp, g.grid, g.est_us),
            Some(f) => println!("  {:<16} N={:<6} K={:<6} NVFP4 split-K {} x {} K tiles, {} slot(s), grid {}x{}x{}  ~{:.1} us", g.linear, g.n, g.k, f.splits, f.kt_per_split, f.slots, f.grid[0], f.grid[1], f.grid[2], g.est_us),
        }
    }
    println!("\nPrefill GEMM tiles (mma.sync, smem <= {} B):", p.target.smem_per_block_optin);
    print_moe_prefill(p);
    for t in &p.gemm { println!("  {:<16} M={:<5} N={:<6} K={:<6} tile {}x{}x{} stages {} warps {} (64x{}) smem {:>6} ctas/SM {} wave_eff {:.2} L2 group {}", t.linear, t.m, t.n, t.k, t.bm, t.bn, t.bk, t.stages, t.warps, t.warp_n, t.smem_bytes, t.ctas_per_sm, t.wave_efficiency, t.group_n); }
    let a = &p.attn;
    println!("\nDecode attention: grid {}x{} (kv_heads x splits), {} warps, smem {} B, GQA group {}", a.grid[0], a.grid[1], a.warps, a.smem_bytes, a.group);
    println!("RMSNorm: {} threads x {} iters of 8 bf16", p.norm.threads, p.norm.iters);
    for n in &p.notes { println!("note: {n}"); }
}

/// Where the harness package is: $SPARKFORGE_HARNESS when set, else the first of
/// `<exe dir>/harness`, `<exe dir>/../harness` and `<exe dir>/../../harness` (a cargo build in
/// `target/<profile>/`) that holds a `pyproject.toml`. The exe path is resolved through symlinks
/// first, so a link on PATH finds the real install. Nothing from the build machine is compiled in,
/// so a binary copied with its `harness/` works wherever both land.
fn harness_dir() -> Result<PathBuf> {
    if let Some(dir) = std::env::var_os("SPARKFORGE_HARNESS").map(PathBuf::from) {
        anyhow::ensure!(dir.join("pyproject.toml").is_file(),
            "no harness package at {} (from SPARKFORGE_HARNESS)", dir.display());
        return Ok(dir);
    }
    let exe = std::env::current_exe()?;
    let exe = std::fs::canonicalize(&exe).unwrap_or(exe);
    let bin = exe.parent().map(PathBuf::from).unwrap_or_default();
    let candidates = [bin.join("harness"), bin.join("..").join("harness"), bin.join("..").join("..").join("harness")];
    candidates.iter().find(|d| d.join("pyproject.toml").is_file()).cloned().ok_or_else(|| anyhow::anyhow!(
        "no harness package beside {} (looked in {}); copy harness/ next to the binary or set SPARKFORGE_HARNESS",
        exe.display(), candidates.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(", ")))
}

/// Whether this process may create entries in `dir` (access(2) with W_OK, for the real user).
fn writable(dir: &Path) -> bool {
    use std::os::unix::ffi::OsStrExt;
    std::ffi::CString::new(dir.as_os_str().as_bytes())
        .is_ok_and(|c| unsafe { libc::access(c.as_ptr(), libc::W_OK) } == 0)
}

/// Where `uv run` keeps the harness environment when the harness directory has none and can't
/// take one (an install under a root-owned prefix): a per-user cache directory named after the
/// harness path, so two installs don't share an environment.
fn user_harness_env(dir: &Path) -> Result<PathBuf> {
    use sha2::Digest;
    let cache = match std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        Some(c) => PathBuf::from(c),
        None => PathBuf::from(std::env::var_os("HOME").filter(|v| !v.is_empty()).ok_or_else(|| anyhow::anyhow!(
            "{} isn't writable and neither XDG_CACHE_HOME nor HOME is set, so there is nowhere to put the harness \
             environment; set UV_PROJECT_ENVIRONMENT", dir.display()))?).join(".cache"),
    };
    let key = sha2::Sha256::digest(dir.as_os_str().as_encoded_bytes());
    let key: String = key[..8].iter().map(|b| format!("{b:02x}")).collect();
    Ok(cache.join("sparkforge").join(format!("harness-env-{key}")))
}

/// Runs the harness package and returns its exit code. With $SPARKFORGE_PYTHON set, that
/// interpreter runs it from source (for a host whose CUDA build of torch lives in its own
/// environment); otherwise `uv run` builds the package's environment.
///
/// Python runs with `-P`, so the working directory isn't put on the import path: run from a
/// downloaded checkpoint directory, a `sparkforge_harness` package in it can't replace this one.
/// The working directory itself is unchanged, so relative paths on the command line keep their
/// meaning.
fn onboard(args: &[String]) -> Result<i32> {
    use anyhow::Context;
    let dir = harness_dir()?;
    let dir = std::fs::canonicalize(&dir).unwrap_or(dir);
    let mut cmd = match std::env::var_os("SPARKFORGE_PYTHON") {
        Some(py) => {
            let mut c = std::process::Command::new(py);
            c.env("PYTHONPATH", dir.join("src"));
            c
        }
        None => {
            let mut c = std::process::Command::new("uv");
            c.arg("run").arg("--quiet").arg("--project").arg(&dir);
            // `-P` keeps the working directory off the import path, but entries the shell put in
            // PYTHONPATH (`.` is common) still come before the environment's site-packages, so a
            // package in the working directory could shadow the harness. The environment uv builds
            // needs none of them.
            c.env_remove("PYTHONPATH");
            // uv puts the environment in <harness>/.venv. A read-only install (no usable .venv, and
            // the directory not writable) gets one in the user's cache instead, built from uv.lock
            // as shipped (`--locked`: the lock can't be rewritten there either). A .venv counts only
            // when it holds pyvenv.cfg and an interpreter that resolves: an empty or half-made one
            // left by setup, or one whose python link is dangling, would send uv to rebuild inside
            // the read-only tree. An environment the caller chose with UV_PROJECT_ENVIRONMENT is
            // left alone.
            let venv = dir.join(".venv");
            let usable_venv = venv.join("pyvenv.cfg").is_file() && venv.join("bin").join("python").exists();
            if std::env::var_os("UV_PROJECT_ENVIRONMENT").is_none() && !usable_venv && !writable(&dir) {
                c.env("UV_PROJECT_ENVIRONMENT", user_harness_env(&dir)?).arg("--locked");
            }
            c.arg("python");
            c
        }
    };
    let status = cmd.arg("-P").arg("-m").arg("sparkforge_harness").args(args).status()
        .context("starting the harness: install uv (https://docs.astral.sh/uv/) or set SPARKFORGE_PYTHON")?;
    Ok(status.code().unwrap_or(1))
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Onboard { args } => std::process::exit(onboard(&args)?),
        Cmd::Gate { oracle, held_out, requests: true, .. } => {
            sparkforge::gate::write_requests(&oracle, held_out.as_deref(), std::io::stdout().lock())?;
        }
        Cmd::Gate { oracle, held_out, answers, json, .. } => {
            let answers = answers.expect("clap requires --answers without --requests");
            let dirs: Vec<&Path> = std::iter::once(oracle.as_path()).chain(held_out.as_deref()).collect();
            let inputs: Vec<&Path> = dirs.iter().copied().chain([answers.as_path()]).collect();
            if let Some(path) = &json {
                sparkforge::gate::refuse_inside(path, &dirs)?;
                sparkforge::results::refuse_input(path, &inputs)?;
            }
            let mut replay = sparkforge::gate::open_transcript(&answers)?;
            let report = sparkforge::gate::gate(&mut replay, &oracle, held_out.as_deref())?;
            // Before anything is printed or written: surplus answers mean the transcript isn't this run's.
            replay.finish()?;
            print!("{}", report.text());
            if let Some(path) = &json {
                sparkforge::results::write_json(path, &inputs, &report)?;
            }
            if !report.pass {
                std::process::exit(1);
            }
        }
        Cmd::NullSteps => sparkforge::judge::timing::null_responder(std::io::stdin().lock(), std::io::stdout().lock())?,
        Cmd::Plan { c, json } => {
            let p = build(&c)?;
            if json { println!("{}", serde_json::to_string_pretty(&p)?) } else { print_plan(&p) }
        }
        Cmd::Gaps { config, json } => {
            let r = sparkforge::gaps::report(&std::fs::read_to_string(&config)?)?;
            println!("{}: family {:?} ({}), {}", config.display(), r.family,
                if r.supported_family { "supported" } else { "not supported" },
                if r.parses { "parses" } else { "does not parse" });
            for g in &r.gaps {
                let v = g.value.to_string();
                let v = if v.chars().count() > 60 { format!("{}...", v.chars().take(57).collect::<String>()) } else { v };
                // Paths and reasons come from the config: escape control characters so each record stays one line.
                use sparkforge::gaps::escape_control;
                println!("  {:<8} {:<14} {} = {v}: {}", if g.blocking { "blocking" } else { "info" }, g.kind.as_str(),
                    if g.path.is_empty() { "(config)".into() } else { escape_control(&g.path) }, escape_control(&g.reason));
            }
            if r.gaps.is_empty() { println!("  no gaps"); }
            if !r.unread_complete { println!("  (the parser stopped at a type mismatch, so later keys were not checked for being read)"); }
            if let Some(p) = json {
                sparkforge::gaps::write_json(&r, &p, &config)?;
            }
        }
        Cmd::Emit { c, out } => {
            let p = build(&c)?;
            let g = codegen::generate(&p);
            let dir = out.join(&g.cache_key);
            std::fs::create_dir_all(&dir)?;
            for (name, body) in &g.files { std::fs::write(dir.join(name), body)?; }
            std::fs::write(dir.join("plan.json"), serde_json::to_string_pretty(&p)?)?;
            std::fs::write(dir.join("manifest.json"), serde_json::to_string_pretty(&g.kernels)?)?;
            println!("wrote {} kernels to {}", g.kernels.len(), dir.display());
        }
        #[cfg(feature = "cuda")]
        Cmd::Load { c, cuda_include } => {
            let g = codegen::generate(&build(&c)?);
            let e = sparkforge::runtime::Engine::load(&g, &cuda_include)?;
            println!("loaded {} kernels for sm_121a", e.len());
        }
        Cmd::Weights { dir } => {
            let t0 = std::time::Instant::now();
            let (mut spec, ck) = open_checkpoint(&dir)?;
            let bytes: u64 = ck.shards.iter().map(|s| s.len).sum();
            if spec.hybrid.is_some() {
                // The tensors are checked before any plan is built; the plan then prices the PLE
                // table at the rows the check found.
                let c = sparkforge::weights::check_hybrid(&ck, &spec)?;
                sparkforge::weights::apply_checked_table(&mut spec, &c);
                let p = checkpoint_plan(&spec);
                println!("{}: {} shard(s), {} tensors, {:.2} GiB, opened and checked in {:.2} s",
                    p.model.arch, ck.shards.len(), ck.tensors.len(), gib(bytes), t0.elapsed().as_secs_f64());
                println!("{} tensors match the plan in name, dtype and shape ({:.2} GB); {} skipped tower tensor(s) ({:.2} GB); PLE table shards of {} rows",
                    c.tensors, c.bytes as f64 / 1e9, c.skipped, c.skipped_bytes as f64 / 1e9, c.table_rows);
                for (g, b) in &c.groups { println!("  {g:<16} {:>9.2} GB", *b as f64 / 1e9); }
                println!("plan prices {:.2} GB of resident text weights with the PLE table at its checked {} rows",
                    p.budget.weight_gib * (1u64 << 30) as f64 / 1e9, spec.hybrid.as_ref().and_then(|h| h.ple.checked_rows).unwrap_or(0));
                for n in p.notes.iter().filter(|n| n.contains("quantized_layers")) { println!("note: {n}"); }
                return Ok(());
            }
            let p = checkpoint_plan(&spec);
            let b = sparkforge::weights::bind(&ck, &p.model)?;
            println!("{}: {} shard(s), {} tensors, {:.2} GiB, opened and validated in {:.2} s",
                p.model.arch, ck.shards.len(), ck.tensors.len(), gib(bytes), t0.elapsed().as_secs_f64());
            println!("bound {} linears ({} fused) and {} other tensors; {} unexpected tensor(s){}",
                b.linears.len(), b.linears.iter().filter(|l| l.fused()).count(), b.others.len(), b.unexpected.len(),
                if b.unexpected.is_empty() { String::new() } else { format!(": {}", b.unexpected.iter().take(5).cloned().collect::<Vec<_>>().join(", ")) });
        }
        #[cfg(feature = "cuda")]
        Cmd::VerifyWeights { dir, cuda_include, drafter: Some(drafter), recording: Some(recording), .. } => verify_drafter_weights(&dir, &drafter, &recording, &cuda_include)?,
        #[cfg(feature = "cuda")]
        Cmd::VerifyWeights { dir, cuda_include, seed, .. } => {
            use sparkforge::verify;
            let (spec, ck) = open_checkpoint(&dir)?;
            let b = sparkforge::weights::bind(&ck, &spec)?;
            let p = checkpoint_plan(&spec);
            // Admission (lock + memory guard) before any CUDA call; held until verification has
            // freed the weights and its reference scratch.
            let admission = sparkforge::weights::admit_load(&ck, &b, true)?;
            let g = codegen::generate(&p);
            let e = sparkforge::runtime::Engine::load(&g, &cuda_include)?;
            let rep = verify::verify_weights(&p, &g, &e, &ck, &b, seed, &admission)?;
            drop(admission);
            // The baseline is the reading admission checked right before allocating, not one taken
            // before waiting for the lock (codex-review fp:69a474a7ea8f on #19).
            println!("{} ({} layers), MemAvailable before the copy {:.1} GiB", p.model.arch, p.model.layers, rep.mem_available_before_load as f64 / (1u64 << 30) as f64);
            // Sampled inside the upload while the weights were resident, not here after they were freed.
            println!("loaded {:.2} GiB into GPU memory in {:.2} s; MemAvailable with the weights resident {}", rep.bytes_copied as f64 / (1u64 << 30) as f64,
                rep.load_secs, rep.mem_available_after_load.map_or("unknown".into(), |a| format!("{:.1} GiB", a as f64 / (1u64 << 30) as f64)));
            println!("{:<13} {:<16} {:>10} {:>5} {:>10} {:>8}", "linear", "case", "max err", "ok", "us", "GB/s");
            let mut fails = 0;
            for r in &rep.rows {
                let ok = r.err.is_none_or(|e| e < verify::TOL);
                fails += !ok as usize;
                println!("{:<13} {:<16} {:>10} {:>5} {:>10} {:>8}", r.linear, r.case,
                    r.err.map_or("-".into(), |e| format!("{e:.2e}")), if r.err.is_none() { "" } else if ok { "yes" } else { "NO" },
                    r.us.map_or("-".into(), |t| format!("{t:.1}")), r.gbs.map_or("-".into(), |g| format!("{g:.0}")));
            }
            anyhow::ensure!(fails == 0, "{fails} check(s) above tolerance {:.4}", verify::TOL);
        }
        #[cfg(feature = "cuda")]
        Cmd::LoadWeights { dir, ple, gather_tokens, gather_queue_depth, gather_threads, gather_only, check_moe_prefill, draft_head, cuda_include } => {
            use sparkforge::{device_weights, load_plan, weights};
            let t0 = std::time::Instant::now();
            let (spec, ck) = open_checkpoint(&dir)?;
            if draft_head {
                println!("{}", sparkforge::draft_head::check(&spec, &ck, &cuda_include, 0x5eed)?.line());
                return Ok(());
            }
            anyhow::ensure!(spec.hybrid.is_some(), "load-weights loads hybrid checkpoints; a dense BF16 one loads with verify-weights");
            let mode = match ple { PleArg::Disk => load_plan::PleMode::Disk, PleArg::Resident => load_plan::PleMode::Resident };
            anyhow::ensure!(!gather_only || mode == load_plan::PleMode::Disk, "--gather-only requires disk PLE");
            let lp = load_plan::plan(&ck, &spec, mode)?;
            println!("{}: {} tensors checked and planned into {} GPU buffers in {:.2} s", spec.arch, lp.check.tensors, lp.buffers.len(), t0.elapsed().as_secs_f64());
            let gather_tokens = gather_tokens as usize;
            let staging = lp.staging_bytes(&ck, weights::STAGING_BYTES);
            let scratch = load_plan::host_scratch_bytes(&lp, &ck, staging, &load_plan::samples(&lp, &ck));
            // The load, its read-back and the timed gather run one after another, so admission
            // reserves the largest of them, with the gather's row IDs counted.
            let gather_peak = if mode == load_plan::PleMode::Disk {
                lp.ple_table.gather_peak_bytes(gather_tokens)?
                    + load_plan::PleReader::workspace_bytes(gather_queue_depth, gather_threads)
            } else { 0 };
            let overhead = if gather_only { gather_peak } else { load_plan::hybrid_overhead_bytes(&lp, scratch, gather_tokens)?.max(gather_peak) };
            // The MoE prefill check runs after the load with the weights resident, so its memory adds.
            let overhead = overhead + if check_moe_prefill { sparkforge::moe_prefill_real::overhead_bytes(&spec, &lp)? } else { 0 };
            let weight_bytes = if gather_only { 0 } else { lp.bytes };
            let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
            let gather = if mode == load_plan::PleMode::Disk {
                format!(", the gather peak {:.1} MiB ({gather_tokens} tokens: rows pinned and on the GPU, row IDs and reader workspace)", mib(gather_peak))
            } else {
                String::new()
            };
            if gather_only {
                println!("admission: {:.3} MiB of gather buffers and workspace", mib(overhead));
            } else {
                println!("admission: {:.2} GiB of weights plus {:.1} MiB of host overhead, the largest of: load scratch {:.1} MiB (staging {:.1} MiB){gather}",
                    gib(weight_bytes), mib(overhead), mib(scratch), mib(staging));
            }
            // Admission before any CUDA call, held until every allocation of this run is made.
            let admission = weights::admit(&weights::admission_lock()?, weight_bytes, overhead, weights::mem_available, weights::ADMISSION_WAIT)?;
            let ctx = cudarc::driver::CudaContext::new(0).map_err(|e| anyhow::anyhow!("opening GPU 0: {e}"))?;
            let (maj, min) = ctx.compute_capability()?;
            anyhow::ensure!((maj, min) == (12, 1), "expected GB10 (cc 12.1), found {maj}.{min}");
            let stream = ctx.default_stream();
            let w = (!gather_only).then(|| device_weights::load_hybrid(&stream, &ck, &lp, &admission, overhead, staging)).transpose()?;
            if let Some(w) = &w {
                let gb = lp.bytes as f64 / 1e9;
                println!("PLE table: {}", match mode {
                    load_plan::PleMode::Disk => format!("on disk ({:.2} GB in {} shards of {} rows, {} bytes per row)", lp.on_disk_bytes as f64 / 1e9, lp.ple_table.shards.len(), lp.ple_table.rows_per_shard, lp.ple_table.bytes_per_row()),
                    load_plan::PleMode::Resident => "resident".into(),
                });
                println!("copied {:.2} GB ({:.2} GiB) into GPU memory in {:.2} s ({:.2} GB/s)", gb, gib(lp.bytes), w.load_secs, gb / w.load_secs);
                // "Before" is the reading admission checked right before allocating, not one taken
                // before waiting for the lock (codex-review fp:69a474a7ea8f on #19).
                println!("MemAvailable: {:.1} GiB before the copy, {} with the weights resident",
                    gib(w.mem_available_before), w.mem_available_after.map_or("unknown".into(), |a| format!("{:.1} GiB", gib(a))));
                println!("read back {} pieces of {} buffers ({:.2} MB) in {:.2} s: all match the checkpoint", w.verified.pieces, w.verified.buffers, w.verified.bytes as f64 / 1e6, w.verify_secs);
                println!("routed-expert scale bytes that are zero or subnormal E4M3 (the grouped prefill GEMMs refuse a layer with any):");
                for (group, n) in &w.nonnormal_scales {
                    println!("  {group:<28} {n}");
                }
            }
            if mode == load_plan::PleMode::Disk {
                let mut reader = load_plan::PleReader::with_threads(gather_queue_depth, gather_threads)?;
                println!("PLE gather backend: {} (requested depth {gather_queue_depth}), {} threads for {gather_tokens} tokens ({} of {gather_threads} rings set up)",
                    reader.backend(), reader.threads_for(&lp.ple_table, lp.ple_table.gather_size(gather_tokens)?.0), reader.rings());
                if let Some(reason) = reader.fallback_reason() {
                    eprintln!("PLE io_uring setup failed: {reason}");
                }
                for (run, seed) in [(1, 0x5eedu64), (2, 0x5eed), (3, 0xfeed)] {
                    let g = device_weights::time_ple_gather(&ctx, &stream, &ck, &lp.ple_table, gather_tokens, seed, &mut reader)?;
                    println!("PLE gather run {run} (seed {seed:#x}): {} tokens x {} rows ({:.2} MB) read into pinned memory in {:.3} ms ({:.1} us/token), copied to the GPU in {:.3} ms",
                        g.tokens, g.rows / g.tokens, g.bytes as f64 / 1e6, g.gather_secs * 1e3, g.gather_secs * 1e6 / g.tokens as f64, g.copy_secs * 1e3);
                }
            }
            if check_moe_prefill {
                let w = w.as_ref().expect("--check-moe-prefill conflicts with --gather-only");
                let t = std::time::Instant::now();
                let results = sparkforge::moe_prefill_real::check(&spec, &lp, &w.buffers, &cuda_include, 0x5eed)?;
                for r in &results {
                    println!("{}", r.line());
                }
                let failed: Vec<String> = results.iter().filter(|r| !r.passed()).map(|r| r.layer.to_string()).collect();
                anyhow::ensure!(failed.is_empty(), "MoE prefill check: layer {} fails (no token compared, an intermediate over {} steps or a block scale over its bound or out of reach of its codes, a token's output at or over 1/64, or the atomic output over its bound)",
                    failed.join(" and "), sparkforge::moe_prefill::INTER_STEPS);
                println!("MoE prefill check passed in {:.1} s", t.elapsed().as_secs_f64());
            }
            drop(w);
            drop(admission);
        }
        #[cfg(feature = "cuda")]
        Cmd::Generate { serve_steps: true, dir, capacity, cuda_include, bf16_storage, .. } => serve_steps(&dir, capacity, &cuda_include, bf16_storage)?,
        #[cfg(feature = "cuda")]
        Cmd::Generate { dir, tokens, steps, temperature, seed, check, tokenizer, bench_ctx, bench_prefill, token_by_token, hc_exact, repeatable, cuda_include, json, no_pdl, capacity, bf16_storage, mtp, mtp_index_share, mtp_draft_head, drafter, drafts, drafter_block, ple, .. } => {
            // clap's `requires` counts a flag's default `false` as present, so this is checked here.
            anyhow::ensure!(capacity.is_none(), "--capacity applies only to --serve-steps");
            let drafting = sparkforge::speculation::drafting_option(mtp.is_some(), drafter.is_some())?;
            let ple = sparkforge::speculation::ple_mode(drafting, ple.map(|p| match p {
                PleArg::Disk => sparkforge::load_plan::PleMode::Disk,
                PleArg::Resident => sparkforge::load_plan::PleMode::Resident,
            }));
            let on = |s: Option<Switch>| s.map(|s| matches!(s, Switch::On));
            let spec = Speculate { drafting, mtp, index_share: on(mtp_index_share), draft_head: on(mtp_draft_head), drafter, drafts, block: drafter_block, ple };
            generate(&dir, &tokens, steps, check, tokenizer.as_deref(), &bench_ctx, &bench_prefill, token_by_token, hc_exact, repeatable, &cuda_include, Sampling { temperature, seed }, json.as_deref(), !no_pdl, bf16_storage.unwrap_or(Storage::Auto).into(), spec)?;
        }
        #[cfg(feature = "cuda")]
        Cmd::Verify { c, cuda_include, bench, seed, json, drafter: Some(drafter), .. } => verify_drafter(c, &drafter, &cuda_include, bench, seed, json.as_deref())?,
        #[cfg(feature = "cuda")]
        Cmd::Verify { c, cuda_include, bench, width_staging, seed, json, allow_gaps, moe_routes, mtp_prompt, verify_prompt, shared_draft_prompt, drafter: None } => {
            use sparkforge::verify;
            // Before the run, so a report path naming an input fails at once (codex-review fp:9a0be9d4c215).
            let inputs: Vec<&std::path::Path> = [c.config.as_path()].into_iter().chain(c.checkpoint.as_deref()).chain(moe_routes.as_deref()).collect();
            if let Some(path) = &json {
                sparkforge::results::refuse_input(path, &inputs)?;
            }
            let text = std::fs::read_to_string(&c.config)?;
            // Before planning and any GPU work, so a run that can't plan or can't set up CUDA still
            // names every gap it set aside, and which of them still stop planning.
            if allow_gaps {
                let listed = sparkforge::gaps::allow_gaps(&text)?;
                if listed.partial() {
                    println!("partial result: planning without {} blocking gap(s); a kernel a removed feature replaces is checked as a stand-in, a check whose behaviour for this model is unknown (an unread key may change it, or nothing has checked the family) reads unknown, neither is counted, and the kernels they would add are not checked:", listed.skipped.len());
                    for line in listed.lines() { println!("{line}"); }
                }
            }
            let (p, allowed) = build_allowing_gaps(&c, &text, allow_gaps)?;
            let g = codegen::generate(&p);
            let set_aside: Vec<sparkforge::results::SkippedGap> = allowed.as_ref().map_or_else(Vec::new, |a| a.records(&g));
            let stand_ins = allowed.as_ref().map_or_else(Default::default, |a| a.stand_ins(&g));
            // Before any CUDA call, so a planned-only model says so even without a GPU.
            codegen::require_generated(&g, &p.model.arch)?;
            let e = sparkforge::runtime::Engine::load(&g, &cuda_include)?;
            let mut rows = verify::run(&p, &g, &e, &verify::Opts { bench, seed, cuda_include: cuda_include.clone(), width_staging, moe_routes: moe_routes.clone() })?;
            if !mtp_prompt.is_empty() {
                let dir = c.checkpoint.as_deref().ok_or_else(|| anyhow::anyhow!("--mtp-prompt needs --checkpoint"))?;
                let (_, ck) = open_checkpoint(dir)?;
                rows.extend(anyhow::Context::context(verify::mtp_layer(&p, &g, &e, &ck, &mtp_prompt), "the MTP layer on real weights")?);
            }
            if !verify_prompt.is_empty() {
                let dir = c.checkpoint.as_deref().ok_or_else(|| anyhow::anyhow!("--verify-prompt needs --checkpoint"))?;
                let (_, ck) = open_checkpoint(dir)?;
                rows.extend(anyhow::Context::context(verify::verify_pass(&p, &g, &e, &ck, &verify_prompt), "the verify pass on real weights")?);
            }
            if !shared_draft_prompt.is_empty() {
                let dir = c.checkpoint.as_deref().ok_or_else(|| anyhow::anyhow!("--shared-draft-prompt needs --checkpoint"))?;
                let (_, ck) = open_checkpoint(dir)?;
                rows.extend(anyhow::Context::context(verify::shared_drafts(&p, &g, &e, &ck, &shared_draft_prompt), "index sharing on real weights")?);
            }
            // A stand-in row, or one whose behaviour for the model is unknown, says so in place of yes/NO, and NO
            // beside it when it failed.
            let ok_width = if rows.iter().any(|r| stand_ins.row(r) || stand_ins.unknown(r)) { 13 } else if rows.iter().any(|r| r.skipped) { 7 } else { 5 };
            println!("{:<28} {:<30} {:>10} {:>ok_width$} {:>10} {:>8}", "kernel", "case", "max err", "ok", "us", "GB/s");
            let mut fails = 0;
            for r in &rows {
                if r.skipped {
                    println!("{:<28} {:<30} {:>10} {:>ok_width$} {:>10} {:>8}", r.kernel, r.case, "-", "skipped", "-", "-");
                    continue;
                }
                let ok = r.err < verify::TOL;
                fails += !ok as usize;
                let us = r.us.map_or("-".into(), |t| format!("{t:.1}"));
                let gbs = r.gbs.map_or("-".into(), |b| format!("{b:.0}"));
                let mark = match (ok, stand_ins.row(r), stand_ins.unknown(r)) {
                    (true, true, _) => "stand-in",
                    (false, true, _) => "NO (stand-in)",
                    (true, false, true) => "unknown",
                    (false, false, true) => "NO (unknown)",
                    (true, false, false) => "yes",
                    (false, false, false) => "NO",
                };
                println!("{:<28} {:<30} {:>10.2e} {:>ok_width$} {:>10} {:>8}", r.kernel, r.case, r.err, mark, us, gbs);
            }
            let skipped: Vec<_> = g.kernels.iter().filter(|k| k.status != "generated").map(|k| k.entry.as_str()).collect();
            if !skipped.is_empty() { println!("not generated yet (skipped): {}", skipped.join(", ")); }
            if let Err(e) = sparkforge::reference::require_dense(&p.model) { println!("decode step check skipped: {e}"); }
            if let Some(t) = verify::token_estimate_us(&p, &rows) {
                println!("decode token, sum of isolated kernel times @ ctx {}: {:.2} ms -> {:.1} tok/s (planner ceiling {:.1})",
                    p.budget.ctx, t / 1e3, 1e6 / t, p.budget.decode_tok_s_ceiling);
            }
            // With the fused MoE layer timed, the same estimate from the per-expert kernels it replaces.
            if rows.iter().any(|r| r.kernel == "moe layer") {
                let before: Vec<verify::Row> = rows.iter().filter(|r| r.kernel != "moe layer").cloned().collect();
                if let Some(t) = verify::token_estimate_us(&p, &before) {
                    println!("  before the MoE layer kernels (router GEMV and a launch per expert): {:.2} ms -> {:.1} tok/s", t / 1e3, 1e6 / t);
                }
            }
            for w in sparkforge::estimate::width_step_estimates(&p, &rows) {
                println!("{}", sparkforge::estimate::width_step_line(&w));
            }
            match sparkforge::estimate::prefill_estimate_us(&p, &rows) {
                Ok((t, tokens)) => println!("prefill, sum of isolated GEMM and attention times for a {tokens}-token prompt: {:.1} ms -> {:.0} tok/s (norms, RoPE and activations not included)",
                    t / 1e3, tokens as f64 * 1e6 / t),
                Err(e) if bench => println!("prefill estimate skipped: {e}"),
                Err(_) => {}
            }
            let report = sparkforge::results::verify_report(&rows, verify::TOL, sparkforge::runtime::cuda_env(e.ctx()), set_aside, &stand_ins);
            // After the table, so a failing run still lists the work it leaves.
            if let Some(a) = allowed.as_ref().filter(|a| a.partial()) {
                println!("Not implemented for this model yet ({} gap(s)):", a.skipped.len());
                for line in a.work_lines(&g) { println!("{line}"); }
                println!("{}", sparkforge::results::partial_summary(&report));
            }
            if let Some(path) = &json {
                sparkforge::results::write_json(path, &inputs, &report)?;
            }
            if report.skipped_checks > 0 {
                println!("{} check(s) skipped for a missing input (see their rows); they are not counted as verified", report.skipped_checks);
            }
            anyhow::ensure!(fails == 0, "{fails} check(s) above tolerance {:.4}", verify::TOL);
            if report.partial { println!("every check passed; the result is partial: only the {} verified check(s) cover kernels this model runs as it runs them", report.verified); }
        }
    }
    Ok(())
}

/// `verify --drafter`: the drafter's kernels, planned beside the model of `c`, whose `lm_head` they use.
#[cfg(feature = "cuda")]
fn verify_drafter(mut c: Common, config: &Path, cuda_include: &str, bench: bool, seed: u64, json: Option<&Path>) -> Result<()> {
    use anyhow::Context;
    use sparkforge::{drafter, runtime::Engine, verify};
    let owned: Vec<PathBuf> = [c.config.clone(), config.to_path_buf()].into_iter().chain(c.checkpoint.clone()).collect();
    let inputs: Vec<&Path> = owned.iter().map(PathBuf::as_path).collect();
    if let Some(path) = json { sparkforge::results::refuse_input(path, &inputs)?; }
    // The head runs once per draft pass, over 1 to 7 rows.
    c.verify_rows = (2..=drafter::MAX_DRAFTS).collect();
    let target = build(&c)?;
    let plan = drafter::plan::DrafterPlan::new(&drafter::DrafterSpec::from_json(&std::fs::read_to_string(config)?)?, &target)?;
    let (tg, g) = (codegen::generate(&target), drafter::codegen::generate(&plan, &GB10));
    let e = Engine::load(&g, cuda_include).context("compiling the drafter's kernels")?;
    let te = Engine::load(&tg, cuda_include).context("compiling the model's kernels")?;
    let rows = verify::drafter::run(&plan, &g, &e, &target, &tg, &te, &verify::Opts { bench, seed, cuda_include: cuda_include.into(), width_staging: false, moe_routes: None })?;
    println!("{:<28} {:<40} {:>10} {:>5} {:>10} {:>8}", "kernel", "case", "max err", "ok", "us", "GB/s");
    let mut fails = 0;
    for r in &rows {
        let ok = r.err < verify::TOL;
        fails += !ok as usize;
        let num = |v: Option<f64>, digits: usize| v.map_or("-".into(), |v| format!("{v:.digits$}"));
        println!("{:<28} {:<40} {:>10.2e} {:>5} {:>10} {:>8}", r.kernel, r.case, r.err, if ok { "yes" } else { "NO" }, num(r.us, 1), num(r.gbs, 0));
    }
    if let Some(path) = json {
        let report = sparkforge::results::verify_report(&rows, verify::TOL, sparkforge::runtime::cuda_env(e.ctx()), vec![], &Default::default());
        sparkforge::results::write_json(path, &inputs, &report)?;
    }
    anyhow::ensure!(fails == 0, "{fails} check(s) above tolerance {:.4}", verify::TOL);
    println!("every drafter kernel passed");
    Ok(())
}

/// `verify-weights --drafter`: a drafter checkpoint on the blocks the reference implementation drafted.
#[cfg(feature = "cuda")]
fn verify_drafter_weights(dir: &Path, drafter: &Path, recording: &Path, cuda_include: &str) -> Result<()> {
    use sparkforge::{drafter as d, verify::drafter::recorded};
    let (spec, big) = open_checkpoint(dir)?;
    let ck = d::weights::DrafterCheckpoint::open(drafter)?;
    let rec = d::recorded::Recording::open(recording, &ck.spec)?;
    let opts = plan::PlanOpts { prefill_tokens: 2048, ctx: 4096, verify_rows: (2..=d::MAX_DRAFTS).collect(), mtp: None };
    let target = plan::build_stored(&spec, &GB10, &opts, plan::Bf16Storage::Auto)?;
    let plan = d::plan::DrafterPlan::new(&ck.spec, &target)?;
    let runs = recorded(&plan, &d::codegen::generate(&plan, &GB10), &target, &codegen::generate(&target), &ck, &big, &rec, cuda_include)?;
    println!("worst row of each layer's output, then of the normalized output (tolerance {:.4} for a layer alone, {:.2} run through)", d::recorded::LAYER_TOL, d::recorded::BLOCK_TOL);
    let mut fails = 0;
    let (mut equal, mut excepted, mut swapped, mut changed, mut all) = (0, 0, 0, 0, 0);
    let mut logits = 0f64;
    for r in &runs {
        let (c, at) = (&r.result, format!("{} rows at {:>5} after {:>4}", r.run.rows, r.run.start, r.run.context));
        fails += !c.passes() as usize;
        equal += c.alone.equal;
        excepted += c.alone.excepted;
        changed += c.through.changed;
        all += r.run.rows as usize - 1;
        swapped += c.swapped.unwrap_or(0);
        logits = logits.max(c.logits);
        println!("{at}: each layer alone {}{} {}", c.alone, if c.swapped.is_none() { ", other candidates" } else if c.logits > d::recorded::LOGIT_TOL { ", other logits" } else { "" }, if c.passes() { "yes" } else { "NO" });
        println!("{at}: run through      {}", c.through);
    }
    println!("{equal} of {all} drafts equal the recorded ones from the recorded candidates; {excepted} not compared, from a choice the reference made by {} or less", d::recorded::SCORE_TOL);
    println!("{swapped} candidates from the recorded hidden states differ, each tied at the cutoff; the others' logits are within {logits:.4} of the row's largest (tolerance {:.4})", d::recorded::LOGIT_TOL);
    println!("{changed} of {all} drafts changed with the block run through");
    anyhow::ensure!(fails == 0, "{fails} of {} recorded blocks differ", runs.len());
    Ok(())
}
