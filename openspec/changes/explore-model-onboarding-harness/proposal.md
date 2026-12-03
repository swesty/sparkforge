# Proposal

> Status: exploration draft (2026-12-01). The open decisions are settled (design.md, "Settled decisions"), and specs and tasks are written.

## Why

sparkforge now runs or plans three different models (Llama 3.1 8B in BF16, Qwen3-30B-A3B in BF16 and NVFP4, and Qwen3.8-Flash-Next-NVFP4), but each one was brought in by hand: new config parsing, new kernel modules, new loader inventory and new reference math. The next model should not cost the same again. If the engine is open source and someone else can't bring their own model in without my setup, most of its value stays on my desk.

The Kernel Engineering capstone card B·04 ("Bring your own inference engine") asks for exactly this: "a harness anyone can point at a new model", where an agent builds the engine for one model on one GPU and "a fixed judge accepts it only when it is correct and at least as fast." The best published results it lists are a from-scratch Rust and CUDA engine for DeepSeek V4.1 Flash, a team that beat SGLang by 15% in four days from an empty repository, and megakernel-zoo's engines at 1.13 to 1.77 times the fastest general engine for one stream.

sparkforge already has most of what such a harness needs: a planner that turns a `config.json` into every kernel shape, a config parser that reports anything it can't plan as an error rather than a silent default, `verify` against an f64 reference, and since PR #62 a coverage guard that fails any generated kernel no check covers. What's missing is the loop that turns those errors into work for agents, the judge that agents can't edit, and a way to run it without my Linear, Gitea and fleet setup.

## What Changes

- A `sparkforge onboard <model>` command. Given a Hugging Face checkpoint and a `harness.toml`, it runs agents in a loop until the model passes the judge and beats the speed bar, or until a budget runs out, and writes a report either way.
- An **oracle** step that runs once per model before any agent starts. It records reference activations and logits under teacher forcing from HF transformers, and an Nsight Systems (nsys) profile of vLLM's decode when vLLM supports the model. Agents can read the fixed prompt set's output but never change it; the held-out set's references are visible only to the judge.
- A **judge**, as a `sparkforge judge` subcommand built from the run's base commit. It never runs candidate code itself: it builds and runs each candidate in a per-attempt GPU container with no network, no credentials and none of the judge's files. It drives the candidate's decode one token at a time, times each step on its own clock, applies the correctness gate already specified in `add-inference-engine` against the oracle (held-out references included, which only the judge can read), writes one JSON result, and keeps a candidate only when it is correct and no slower than the best engine so far. In a separate pass it profiles the kept candidate with nsys and turns the trace into a ranked table (overlapping kernels grouped into windows, measured against the planned time for their bytes, and the gaps between launches) that becomes the agents' next task list.
- A read-only **knowledge pack** mounted in the sandbox: the GB10 target model, the op classes sparkforge plans and how to add one, current architecture patterns, batch-1 decode kernel practice, including the order in which to reach for byte levers, and how the first three models were brought in. It holds only material written for it, under the repository's license.
- An **agent sandbox** with no GPU and no secrets. Its only network access is a local proxy to the coding-model endpoint, which holds the API key and counts tokens, so the token budget is enforced outside the agents.
- A **ledger** of plain files in the run directory: tasks, attempts, measurements, worklog and the final report. A Linear adapter is optional, so nobody needs Linear to use the harness.
- Two kinds of run. An **onboard** run takes its tasks from planner errors on a model sparkforge doesn't support yet. An **improve** run takes its tasks from the nsys ranking on a model it already supports, which lets anyone start from someone else's kernels and try to beat them.
- A **kernel registry** in a `registry/` directory of this repository: accepted kernels kept as CUDA source, keyed by target, op class, format and fixed shape, each with the judge record that accepted it. Every run looks there first, so the set of known-good GB10 kernels grows as people use the harness. A recorded number is never trusted: the local judge re-verifies and re-times every registry kernel before using it.
- Run limits as user parameters (the hyperparameters of the harness): which coding models to use and for which role, wall-clock time, tokens or dollars, GPU time, parallel agents, acceptance tolerances and the speed bar.

Expected GB10 effect: none on the models sparkforge already runs, until an improve run lands a faster kernel. For each onboarded model the bar is to pass the golden diff and decode at least as fast as vLLM, one stream, on the same GB10, measured with `sparkforge generate` and the same vLLM baseline harness used for Flash Next (SHA-774), on the same pre-tokenized prompts. The ledger also records time to an accepted engine and tokens spent, which is the number to compare with "beat SGLang by 15% in four days".

## Capabilities

### New Capabilities
- `model-onboarding`: running a bounded agent loop against a checkpoint, including the oracle, the judge and its acceptance rule, the nsys ranking, the agent sandbox and its budget proxy, the knowledge pack, the run ledger, and the harness parameters. Correctness is `add-inference-engine`'s requirement "Correctness is gated before speed is claimed", referred to rather than restated, since that capability isn't archived yet.
- `kernel-registry`: storing accepted kernels with their judge records and provenance, looking them up by target, op class, format and shape, and re-verifying them locally before use.

### Modified Capabilities
- `gpu-verification`: `verify` can write its result as JSON, so the judge reads numbers rather than text, and `verify --allow-gaps` checks every kernel the planner can plan for a config that still has gaps, so staged gap fixes can be verified before the whole model is supported. The nsys ranking and the acceptance rule stay in `model-onboarding`.
- `gpu-runtime`: the decode bench (`generate --bench-ctx`) can write its step times as JSON too, and `generate --serve-steps` runs decode one forced token per request, so the judge can time and check each step from outside the candidate.
- `model-config`: a gap report (`sparkforge gaps`) lists every reason a config can't be planned, not only the first, and every config key the parser doesn't read, each marked as blocking or informational, so the harness can turn the blocking ones into tasks and a key like `final_logit_softcapping` can't be silently ignored.

## Impact

- **Code:** in Rust, a `judge` subcommand, an `onboard` subcommand that starts the orchestrator, and JSON output for `verify` and the bench. In a Python package in this repository, the orchestrator, the oracle, the sandbox driver and the proxy. Also the `registry/` format and the knowledge pack. The existing planner, codegen, loader and `generate` are used as they are.
- **Dependencies:** a container runtime (Docker by default) for the agent sandbox, and the NVIDIA Container Toolkit for the candidate container, Nsight Systems on the GPU host, Python with HF transformers for the oracle, and an OpenAI-compatible endpoint for the coding models (cloud or local).
- **Hardware:** one DGX Spark. The oracle's reference model has to fit in its 128 GB of unified memory, so the user stops any serving lane on that GPU before a run. The judge refuses to time while another process holds the GPU, and the harness never stops or restarts serving itself.
- **Delivery:** I'll still track this work in Linear through Code Factory; the harness itself doesn't need it.

## Non-goals

- Batched or high-load serving. Card B·04 also asks for engines that beat vLLM and SGLang at high load; sparkforge serves one stream, and this change doesn't change that.
- Targets other than GB10. An `sm_120` target (RTX PRO 6000 or RTX 5090) is a separate exploration.
- GPU passthrough into a microVM. Agents never touch the GPU in this design, so the sandbox doesn't need it.
- A hosted registry service. The registry is files in a git repository that people contribute to by pull request.
- Bit-identical output to vLLM. Correctness is judged against the oracle's reference, as for Flash Next.
- Replacing Code Factory for my own work on sparkforge.
