# Design

> Status: exploration draft (2026-12-01). The five open decisions were settled on 2026-12-01 and are recorded in "Settled decisions" at the end; `specs/` and `tasks.md` come next.

## Context

See proposal.md for the motivation. What exists today and shapes the approach:

- **Bringing in a model is manual.** `config.rs` checks for specific `model_type` values (for example `qwen4_exp` for Flash Next) and rejects other hybrid models. The Flash Next modules (`gdn.rs`, `hc.rs`, `qsa.rs`, `moe.rs`, `inventory.rs`, `ple_io.rs`) are about 950 lines. `reference.rs` covers one dense decode step, and the README lists the loader as dense BF16 Llama-family only for real checkpoints.
- **The judge exists in pieces.** `verify` diffs every generated kernel against an f64 CPU reference (tolerance 1/64) and times it with weights rotated out of L2. Since PR #62 (SHA-857) it fails on any generated kernel that no check covers. The Flash Next golden diff uses activations dumped teacher-forced from the fleet's own engine (add-inference-engine design, "Per-layer golden diff").
- **Profiling already works on a Spark.** Nsight Systems runs on spark-5, including graph-node tracing for sparkforge's one-graph-per-step decode (`sparkforge-probes/runs/2026-12-01-SHA-774-nsys-node-*`). Nsight Compute has also run there.
- **The current bottleneck was found by a timeline, not a benchmark.** Flash Next's decode kernels read 235 to 250 GB/s on their own, yet decode falls from 26.8 tok/s on a 103-token prompt to 17.5 tok/s from 2,048 tokens on. A node-level nsys trace (SHA-915) showed `qsa_sparse_attention` growing from 1.12 ms to 23.5 ms per step, +22.40 ms of the +22.54 ms total, because its cost depends on how many positions the indexer selects. `verify --bench` times kernels at fixed sizes and couldn't show that. Producing this kind of finding automatically is the judge's feedback job (decision 5).
- **My own agent pipeline isn't portable.** Code Factory needs Linear, my Gitea and GitHub setup, and fleet-scoped LiteLLM keys. Its bounded-factory work has two patterns worth carrying over: a fresh sandbox that re-runs the pinned verifier and ignores the agent's own exit status, and a model key restricted to chat-completion routes.

## Goals / Non-Goals

**Goals:**
- One command, one config file, and four prerequisites for someone else: a DGX Spark, the checkpoint, an OpenAI-compatible endpoint and key, and Docker.
- A judge that no agent can edit or talk its way past.
- Feedback that tells the agents where the time goes, not only whether they passed.
- Agents that start with what a kernel engineer would bring: current transformer architecture patterns, the GB10 target's limits, and how sparkforge already brought three models in.
- A registry that lets one person's accepted kernel become another person's starting point.

**Non-Goals:**
- A general multi-target design. Only `target.rs`'s GB10 model is in scope.
- A scheduler for many users or a hosted service.

## Decisions

The overall flow, with what each part may touch:

```
 harness.toml + checkpoint
          |
          v
 +-----------------+   read-only    +-----------------------------+
 | oracle (once)   |--------------->| golden activations, logits  |
 | HF transformers |                | vLLM nsys baseline profile  |
 | + vLLM + nsys   |                +-----------------------------+
 +-----------------+                      |               ^
          |                               | read          | read
          v                               v               |
 +-----------------+  tasks   +------------------+  patch  +---------------------+
 | planner         |--------->| agent sandbox    |-------->| judge (owns GPU)    |
 | (cannot-plan    |          | no GPU, no keys  |         | verify + coverage   |
 |  list = tasks)  |          | proxy -> model   |<--------| golden diff + bench |
 +-----------------+          +------------------+ ranked  | nsys pass, ncu opt. |
                                       ^           table   +---------------------+
                                       |                      |        |
                               +---------------+   accepted   |        |
                               | kernel        |<-------------+        v
                               | registry      |              +-----------------+
                               +---------------+              | ledger (files)  |
                                                              | Linear optional |
                                                              +-----------------+
```

1. **A shared generator, with agents filling only the gaps.** Card B·04 describes an agent writing each engine from scratch. Here the planner and codegen handle every op class they already know, and the agents write only what the planner reports as missing: a new op class, a weight format, a loader inventory entry, reference math. *Alternative:* a fresh engine per model. Rejected because it throws away kernels that have already passed the judge, and a model close to one sparkforge supports should cost almost nothing to bring in.

2. **The oracle comes from outside sparkforge and runs before any agent.** It loads the checkpoint in HF transformers and saves teacher-forced activations at every layer boundary and the final logits on a fixed prompt set. When vLLM supports the model, it also runs vLLM's decode under nsys and saves the report and a summary. *Alternative:* agents write the f64 reference for a new op class next to the kernel. Rejected because a misreading of the model math would land in both and pass. Checkpoints load as safetensors only, and any `trust_remote_code` modelling code runs inside the sandbox, not on the host.

3. **Agents never touch the GPU; the judge does.** Agents work in a container with no GPU, no credentials and no network except the budget proxy. They hand the judge a patch. The judge applies it to a clean tree on the host, builds, and runs the checks. This also makes the judge fixed by construction, since nothing inside the sandbox can modify it. *Alternative:* agents in microVMs with the GPU passed through. Rejected for now: Firecracker has no PCI passthrough, and I don't know of VFIO passthrough for GB10's integrated GPU (unverified). Docker is the default backend; OpenShell or a microVM can be added behind the same interface.

4. **The budget proxy holds the key and counts tokens.** It speaks the OpenAI-compatible API, routes each role to the model the user configured, reads token usage from every response, and refuses calls once the token or dollar limit is reached. The orchestrator then stops the agents and writes the report.

5. **Acceptance runs without the profiler; feedback runs with it.** Correctness is the existing gate from `add-inference-engine` ("Correctness is gated before speed is claimed": per-layer error within 1.5 times the reference's noise floor, a top-1 agreement minimum, logprob and log-likelihood checks), run against the oracle's files; this change doesn't define a second golden diff. The judge decides keep or discard from unprofiled runs, because tracing adds overhead. A kept candidate then gets a separate nsys pass with graph-node tracing. The judge turns the trace into a short ranked table: each kernel's measured time against the planner's expected time from its bandwidth model, the gap between launches, and launch overhead as a share of the step. That table, not the raw `.nsys-rep`, goes to the agents; the reports go in the ledger. Nsight Compute runs only on the one or two kernels the ranking flags, and counts against the GPU-time limit, since its replays are slow.

6. **Two task sources, one loop.** An onboard run's first tasks are the planner's cannot-plan list. An improve run's tasks are the nsys ranking on a model that already works. After the first accepted engine, an onboard run turns into an improve run until the speed bar or a budget is reached.

7. **The ledger is plain files.** The run directory holds `tasks.json`, one record per attempt (patch, judge output, measurements), the profiles, `worklog.md` and `report.md`. A Linear adapter can mirror tasks for my own use. *Alternative:* a database. Rejected because files diff, survive a crash and need no service.

8. **The registry is a `registry/` directory in this repository.** It versions with the binary that re-verifies it and uses the same pull-request flow; it can move to its own repository once outside contributions arrive. Each entry is keyed by target (`sm_121a`), op class, weight format and the fixed shape tuple, and carries the CUDA source (or generator parameters), the judge record that accepted it (verify result, microseconds, GB/s, host, driver, CUDA version, harness version) and its provenance (model, run id, coding model used). Contributions arrive as pull requests. Before a run uses an entry, the local judge re-verifies and re-times it on that machine, and the fastest entry that passes there wins. *Alternative:* trust contributed numbers. Rejected because hardware, driver and session bandwidth vary (sparkforge's own `lm_head` reference read 235 to 251 GB/s on different days).

9. **Run limits are parameters.** `harness.toml` carries: coding model per role (planner, implementer, reviewer); wall-clock limit; token or dollar limit; GPU-time limit; parallel agents; acceptance tolerances (per-layer error, top-1 agreement); the speed bar (default: vLLM single-stream on the same GPU); the target; the sandbox backend; and whether to consult or contribute to the registry.

10. **The judge is Rust; the orchestrator is Python.** A `sparkforge judge` subcommand runs verify, the coverage guard, the correctness gate, the bench and the nsys ranking, and writes one JSON result, so everything that decides acceptance lives in the pinned binary. A Python package in this repository runs the oracle (HF transformers needs Python), the sandbox, the budget proxy, the agent loop and the ledger; `sparkforge onboard` starts it. `verify` and the bench gain a JSON output for this, which is also useful in CI logs and PR evidence. *Alternatives:* all Rust (adds an async HTTP stack sparkforge doesn't have, for a proxy and container driver that don't decide acceptance), or all Python (puts the acceptance rule outside the pinned binary).

11. **Agents get a read-only knowledge pack.** The sandbox mounts a directory of documents written for this harness: the GB10 target model (from `target.rs` and the openspec context: SM count, shared memory, L2, bandwidth, `mma.sync` shapes, no `tcgen05`/TMEM/WGMMA), a catalog of the op classes sparkforge plans with how to add one, current architecture patterns (sliding-window and global attention, looped layers, softcaps, hybrid linear attention, MoE routing variants), batch-1 decode kernel practice (bandwidth-bound GEMV, fusion, launch count, split-K), and the history of how Llama, Qwen3-30B-A3B and Flash Next were brought in. The pack is Apache-2.0 like the repository, so it contains only material written for it, not course or book text. Its version is recorded in each run's ledger, so a result can be tied to what the agents were told. *Alternative:* let agents find this themselves. Rejected because it spends the token budget rediscovering facts that don't change between runs.

## Risks / Trade-offs

- [The per-architecture work may be mostly loader and reference code, not kernels] -> Measure it early: give an agent only a checkpoint and the judge for a model one step from what sparkforge supports, and count what it had to write by hand.
- [The oracle may not exist for a new architecture: HF transformers can lack it, the BF16 model may not fit in 128 GB (Flash Next's golden activations come from a 4-layer side engine of the fleet stack instead), or vLLM may not run it for a speed bar] -> A large model's oracle can run at checkpoint precision or a few layers at a time. Without any reference the model can't be onboarded and the run says so. Without vLLM, the speed bar falls back to the planner's byte ceiling and the report says which bar was used.
- [Registry kernels are untrusted code that runs on someone's GPU] -> Source only, never prebuilt cubins, reviewed before merge. GB10 shares memory coherently with its Grace CPU, so a hostile kernel may be able to read the host memory of the process that launches it (inference; to be verified). The judge process therefore holds no secrets and runs as its own user, apart from the proxy.
- [Agents can overfit the judge: pass the fixed prompts and the tolerance with wrong math elsewhere] -> The coverage guard, a held-out prompt set the agents never see, and random-input `verify` runs at every accepted step.
- [Profiling changes what it measures] -> Acceptance never uses profiled runs (decision 5).
- [The judge shares the GPU with serving] -> The judge stops serving lanes before each run and restarts them after, as the Flash Next runtime work already does on spark-5.
- [Contributed kernels need a clear license] -> Contributions are Apache-2.0 like the repository; the registry records the contributor.
- [Inkling 2 Mini is a long jump, not one step] -> Its config names about eight op classes sparkforge doesn't plan (decision 2 below). A nearer model whose new ops overlap Inkling's is run first as a rehearsal, and if Inkling isn't accepted by the deadline, the report states how far the agents got and what it cost. That is still a result.
- [The correctness gate lives in an unarchived change] -> `inference-engine` exists only in `add-inference-engine` until that change is archived, so this change refers to its requirement rather than modifying it.

## Settled decisions

Settled on 2026-12-01; the specs and task breakdown follow from these.

1. **Capstone scope (the version demoed 27 December ET):** the minimal cut. Docker sandbox, one coding-model endpoint, wall-clock and token limits, file ledger, judge on the host, nsys ranked feedback, the knowledge pack (decision 11), and one held-out model onboarded end to end. The registry is local only: lookup and re-verify, no contribution flow. MicroVMs, per-role models, the Linear adapter and registry contributions come after.
2. **Held-out model: Inkling 2 Mini, text-only decode, with a nearer model as the rehearsal.** `thinkingmachines/Inkling-2-Mini` (Apache-2.0, a 19.5 GB checkpoint in mixed NVFP4 and MXFP8) lists one DGX Spark as supported hardware, and its model card names a Hugging Face transformers path and vLLM and SGLang recipes, so the oracle and the speed bar both exist. sparkforge already handles its NVFP4 and MXFP8 mixed precision, `qk_norm`, short conv1d, routed MoE, GQA and `text_config`. Read from its `config.json` alone, so to be confirmed against the modelling code, the new parts are: the three-pass loop over layers 6 to 17 with a rank-64 gate; 20 local layers with a 1024-token sliding window beside global layers; a relative-position term (`d_rel`, `rel_extent`, and no `rope_theta`); log-scaled attention, value norm and Q/K L2 clipping; attention-residual blocks every six layers; MLP gate and up softcaps, a router bias and `route_scale`; a final logit softcap; and a 201K vocabulary. The rehearsal model, run by 13 December, is chosen in the specs so that its new ops are a subset of these (sliding-window attention and softcaps, for example). The vision tower is out of scope.
3. **The registry lives in this repository** (decision 8).
4. **Split: Rust judge, Python orchestrator** (decision 10).
5. **Spec homes.** `gpu-verification` is modified for one thing: `verify` and the bench can write a JSON result. The correctness gate is `add-inference-engine`'s existing requirement, referred to rather than restated. `model-onboarding` owns the acceptance rule, the nsys ranking, the sandbox, the proxy, the ledger, the knowledge pack and the parameters.
