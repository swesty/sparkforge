# Spec Delta

## Purpose

Brings a new model into sparkforge with a bounded loop of coding agents: an oracle records the reference once, agents write only what the planner can't plan, and a fixed judge on the GPU keeps a change only when it is correct and no slower.

## ADDED Requirements

### Requirement: An onboard run ends with a report whatever the outcome

`sparkforge onboard <checkpoint> --config <harness.toml>` SHALL run one bounded run and stop when the engine is accepted and meets the speed bar, or when any limit in the config is reached. Either way it SHALL write `report.md` in the run directory, and it SHALL exit zero only when the speed bar was met.

#### Scenario: Speed bar met
- **WHEN** an accepted engine decodes at least as fast as the speed bar at every configured context
- **THEN** the run stops, writes the report and exits zero

#### Scenario: Token limit reached first
- **WHEN** the token limit is reached before any engine is accepted
- **THEN** the run stops the agents, writes a report saying no engine was accepted, and exits non-zero

### Requirement: Run parameters come from one file and are checked before any work

`harness.toml` SHALL hold every run parameter: coding endpoint and model per role, wall-clock, token, dollar and GPU-time limits, parallel agents, acceptance tolerances, speed bar, bench contexts, sandbox backend and registry use. An unknown key, or a missing coding endpoint or limit, MUST stop the run before the oracle starts, naming the key.

#### Scenario: Misspelled key
- **WHEN** `harness.toml` contains `wallclock_limit` instead of `wall_clock_limit`
- **THEN** the run exits before the oracle starts, naming `wallclock_limit`

#### Scenario: No limit at all
- **WHEN** neither a token nor a dollar limit is set
- **THEN** the run refuses to start, since nothing would bound the agents' spending

### Requirement: The oracle records the reference before any agent starts

Before the first agent starts, the oracle SHALL load the checkpoint in HF transformers and save, teacher-forced on a fixed prompt set and a separate held-out prompt set, the activations at every layer boundary and the final logits, with a checksum of each file. A run SHALL NOT start agents without a complete oracle.

#### Scenario: Oracle output
- **WHEN** the oracle finishes for a model
- **THEN** the run directory holds per-layer activations and logits for both prompt sets and a manifest of their checksums

#### Scenario: Architecture HF transformers can't load
- **WHEN** HF transformers can't load the checkpoint
- **THEN** the run stops before any agent starts and the report says no reference was available

### Requirement: The oracle measures its own noise floor

The correctness gate's limits are multiples of the reference's noise floor, so the oracle SHALL also run the reference twice in ways that differ only in kernel rounding and record the per-layer error, top-1 agreement and logprob differences between the two as that model's floor.

#### Scenario: Floor recorded
- **WHEN** the oracle finishes
- **THEN** the run directory holds the model's noise floor, and the judge's limits for that run are computed from it

#### Scenario: Identical runs
- **WHEN** the two reference runs give bit-identical outputs, so the floor would be zero
- **THEN** the oracle reports that it couldn't measure a floor and the run stops before any agent starts

### Requirement: The oracle runs no remote modelling code on the host

The oracle SHALL load weights from safetensors only. A checkpoint that needs remote modelling code (`auto_map` or `trust_remote_code`) SHALL be refused unless `harness.toml` allows it, and when allowed, that code SHALL run in a container with no network and no credentials.

#### Scenario: Remote code not allowed
- **WHEN** a checkpoint's config has an `auto_map` and `harness.toml` doesn't allow remote code
- **THEN** the run stops before the oracle loads anything, naming the `auto_map` entry

### Requirement: The speed bar is vLLM on the same GPU when vLLM runs the model

When vLLM supports the model, the oracle SHALL measure vLLM's single-stream greedy decode on the same GPU at each bench context, on the same pre-tokenized prompts, and that SHALL be the speed bar unless `harness.toml` sets another. Otherwise the bar SHALL be the planner's byte ceiling. The report SHALL say which bar was used.

#### Scenario: vLLM can't run the model
- **WHEN** vLLM fails to load the model
- **THEN** the speed bar is the planner's ceiling and the report names it as the bar used

#### Scenario: vLLM profile kept
- **WHEN** vLLM runs the model
- **THEN** the oracle also keeps an Nsight Systems profile of its decode in the run directory

### Requirement: Agents have no GPU, no credentials and no network but the proxy

Agents SHALL run in a sandbox with no GPU device, no credentials in the environment or filesystem, and no network route except the local budget proxy. The oracle's files and the knowledge pack SHALL be mounted read-only.

#### Scenario: Outbound request
- **WHEN** an agent tries to reach any address other than the proxy
- **THEN** the connection fails

#### Scenario: Writing the oracle
- **WHEN** an agent tries to write to an oracle file
- **THEN** the write fails

### Requirement: The budget proxy holds the key and enforces the token limit

The proxy SHALL hold the coding endpoint's key, forward each role's requests to the model configured for it, and record the token usage of every response. Once the token or dollar limit is reached, it SHALL refuse further requests, and the run SHALL stop.

#### Scenario: Limit reached mid-run
- **WHEN** a response takes the run's token count past its limit
- **THEN** the next request is refused, the agents are stopped and the report records the tokens used per role and model

#### Scenario: Wall-clock limit
- **WHEN** the wall-clock limit passes while an agent is working
- **THEN** the run stops that agent, judges nothing further and writes the report

### Requirement: Agents hand the judge a patch and the judge applies it to a clean tree

An agent's only output SHALL be a patch. The judge SHALL apply it to a clean checkout of the run's base commit, outside the sandbox. A patch that touches the judge, `verify`, the harness, the oracle's files or the knowledge pack MUST be rejected without being built.

#### Scenario: Patch edits verification
- **WHEN** a patch changes the code that runs `verify`
- **THEN** the judge rejects it unbuilt and records the rejected paths in the ledger

#### Scenario: Patch doesn't apply
- **WHEN** a patch doesn't apply to the clean tree
- **THEN** the attempt is recorded as failed and nothing is built

### Requirement: The judge runs with the GPU otherwise idle

Before it times anything, the judge SHALL check that no other process is using the GPU, and it SHALL refuse to time if one is, naming the process.

#### Scenario: Serving lane still up
- **WHEN** a vLLM server holds the GPU at the start of a judge run
- **THEN** the judge refuses to time and names the vLLM process

### Requirement: A candidate is kept only if it is correct and no slower

The judge SHALL keep a candidate only when `verify` and the coverage guard pass, the correctness gate "Correctness is gated before speed is claimed" (add-inference-engine) passes against the oracle on both prompt sets, and its median unprofiled decode step at each bench context is no slower than the incumbent's beyond the configured tolerance.

#### Scenario: Correct but slower
- **WHEN** a candidate passes every check but its median step at 4K is 3% slower than the incumbent's, with a 1% tolerance
- **THEN** the judge discards it

#### Scenario: Faster but wrong on held-out prompts
- **WHEN** a candidate is faster and passes on the fixed prompts but fails the gate on the held-out prompts
- **THEN** the judge discards it

#### Scenario: First engine
- **WHEN** there is no incumbent yet
- **THEN** the first candidate that passes every correctness check is kept, whatever its speed

### Requirement: The judge writes one JSON result per attempt

For each attempt the judge SHALL write one JSON document outside the sandbox, holding the decision (kept, discarded or rejected), each check's result, the step times at each context, the host, driver and CUDA version, and the commit judged. Agents SHALL receive a copy.

#### Scenario: Discarded attempt
- **WHEN** a candidate is discarded for being slower
- **THEN** its JSON result says discarded, gives both step times, and every correctness check shows passed

### Requirement: Kept candidates are profiled and the profile becomes a ranked table

After keeping a candidate, the judge SHALL profile its decode step in a separate Nsight Systems run with graph-node tracing and turn it into a table ranking each kernel by measured time over the planner's expected time, with the gaps between launches and launch overhead as a share of the step. The table SHALL go to the agents; the report SHALL go in the ledger.

#### Scenario: One kernel far over plan
- **WHEN** a sparse-attention kernel takes 23.5 ms of a 57.2 ms step against a planned 1.1 ms
- **THEN** it is the first row of the ranked table

### Requirement: Profiled runs never decide acceptance

A keep or discard decision SHALL use only unprofiled runs. Nsight Compute SHALL run only on kernels the ranked table flags, and its time SHALL count against the GPU-time limit.

#### Scenario: Profiler overhead
- **WHEN** the profiled step is slower than the unprofiled one
- **THEN** the acceptance decision already made is unchanged

### Requirement: Tasks come from the planner's gaps first, then from the ranking

An onboard run's first tasks SHALL be the gap report from model-config: every feature the parser can't plan and every config key it doesn't read. Once an engine is kept, new tasks SHALL come from the ranked table until the speed bar or a limit is reached. An improve run SHALL start from the ranked table on a supported model.

#### Scenario: Unsupported model
- **WHEN** onboarding starts on a model with a sliding-window attention layer sparkforge doesn't plan
- **THEN** the first task list includes that layer type, taken from the gap report

#### Scenario: Improve run
- **WHEN** an improve run starts on Flash Next
- **THEN** its first tasks come from the ranked table, not from the gap report

### Requirement: The ledger is plain files written as the run goes

The run directory SHALL hold the task list, one record per attempt (patch, judge result, measurements), the profiles, a worklog and the report, each written when the step that produces it finishes. No external service SHALL be needed to run or read a run.

#### Scenario: Run killed
- **WHEN** a run is killed during an attempt
- **THEN** every finished attempt's patch and judge result are on disk

#### Scenario: No tracker configured
- **WHEN** a run starts with no issue tracker configured
- **THEN** it runs and writes its ledger as usual

### Requirement: The report states the outcome and what it cost

`report.md` SHALL state whether an engine was accepted, the speed bar and which kind it was, decode tok/s against the bar at each context, wall-clock time, tokens and dollars per role and model, GPU time, the kernels added, and the knowledge pack and harness versions.

#### Scenario: Not accepted by the deadline
- **WHEN** the wall-clock limit ends a run with no accepted engine
- **THEN** the report lists the gap-report items that were and weren't closed, and the cost so far

### Requirement: Agents get a read-only knowledge pack

The sandbox SHALL mount a knowledge pack covering the GB10 target model, the op classes the planner supports and how one is added, current architecture patterns, batch-1 decode kernel practice and how earlier models were brought in. Every file SHALL be written for the pack and carry its author and the repository's license; the pack's version SHALL be in each run's ledger.

#### Scenario: Pack version recorded
- **WHEN** a run starts
- **THEN** the ledger records the knowledge pack's version

#### Scenario: File without a license header
- **WHEN** a pack file has no author and license header
- **THEN** `cargo test` fails, naming the file

#### Scenario: GB10 facts match the target model
- **WHEN** the pack's GB10 page and `target.rs` disagree on SM count, shared memory per block, L2 size or bandwidth
- **THEN** `cargo test` fails, naming the value
