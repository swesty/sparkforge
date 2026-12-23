# Design

## Context

See proposal.md for why. Current state (sparkforge `4cafcc1`):

- `plan::Bf16Storage` has `Checkpoint` (the `#[default]`) and `Bf12`. `plan::build` plans `Checkpoint` and never
  fails; `plan::build_stored` takes the choice. `packs_head` and `packs_down` decide what is packed and return an
  error for an eligible linear no 12-bit kernel takes (head K not a multiple of 512 or above 65,536, head activation
  over the block's shared memory; down mixer of other than 4 streams, by-thread width, or no down kernel).
- The CLI's `Storage` value enum (`src/main.rs`) has `checkpoint` and `bf12`, `default_value = "checkpoint"` on
  `Common` (`plan`, `emit`, `load`, `verify`) and on `generate`. `generate --serve-steps` rejects any value but
  `checkpoint` with `ensure!`.
- Nothing downstream of the plan reads the storage choice: the load plan, codegen and the decode binding follow each
  op's `bf12` flag and the packed down linears the plan records. So a new choice is a planner change plus the CLI.

## Goals / Non-Goals

**Goals:**
- `auto` plans exactly what `bf12` plans whenever `bf12` succeeds, and never fails where `checkpoint` succeeds.
- The default plan of a model with no hybrid mixer is unchanged byte for byte, with no new note.

**Non-Goals:**
- Load-time fallback after an escape overflow (see Decisions 3).
- Changing `plan::build` or `Bf16Storage::default()`; tests and tools that call the library keep `Checkpoint`.

## Decisions

1. **`auto` is a mode of the existing deciders, not a second code path.** `packs_head` and `packs_down` already
   compute, per linear, either "packed" or an error naming the linear and the reason. Under `Auto` the same checks
   run; an error becomes a kept linear plus a plan note carrying the same message (without the "run with
   `--bf16-storage checkpoint`" advice, which only applies to `bf12`). `packs_down` keeps going after a kept linear,
   so a mixer's two down linears are decided independently (in practice they share streams and hidden, so they
   are kept or packed together). Alternative: a separate eligibility function for `auto`. Rejected: two lists of
   conditions drift, and the strict `bf12` errors are the reviewed source of truth for what a 12-bit kernel takes.

2. **Notes name the storage the plan ran with.** Every existing `BF16 storage bf12: ...` note is formatted with the
   storage's name, so `auto` plans say `BF16 storage auto: ...`. Under `auto` a model with no hybrid mixer adds no
   note at all (nothing can ever be eligible, and dense plans should not change); a hybrid model with nothing packed
   keeps the "nothing is packed" note, which matters there.

3. **No fallback after the data is read.** The escape-table size is fixed by shape so the load budget is known from
   headers (weight-loading). Re-planning after an overflow would make the budget data-dependent and could replan
   after other matrices are already on the GPU. Under `auto`, an overflow fails the load with the existing message,
   which names `--bf16-storage checkpoint`. Flash Next's checkpoint fits (probes `SHA-916-decode-byte-budget`
   §4 and §9: at most 29 escapes per row against 64, at most 41 per injection table against 80).

4. **CLI default.** `Storage` gains `Auto`; `Common.bf16_storage` defaults to `auto`. On `generate` the field becomes
   `Option<Storage>` with no clap default, resolved to `Auto` for decode; `--serve-steps` rejects only an explicit
   `bf12` or `auto` (no option and an explicit `checkpoint`, which it accepted before, still run it), so the default
   no longer trips it. Alternative: keep a clap default and ask clap whether the value came from the
   command line. Rejected: the derive API does not expose the value source without dropping to `ArgMatches`.

5. **Measurement.** No kernel source changes, so `verify --bench` of Flash Next with no option (now `auto`) must
   still pass with the 12-bit rows, as at `3632696`. The step claim is checked by six randomized pairs of 4K
   `generate` at this change's head: no option against `--bf16-storage checkpoint` (one build), same 256 output ids
   required in every run. The same runs report the load's open, copy and read-back seconds for both. This stops the
   spark-5 lane, so it waits for a go-ahead.

## Risks / Trade-offs

- [A new hybrid checkpoint whose data overflows the escape tables fails to load by default] → The message names the
  tensor and `--bf16-storage checkpoint`; the fit is measured per checkpoint (`exponent_fit.py`) before onboarding.
- [Default plan output of Flash Next changes, which tools or notes may compare against 7.34 GB] → README and
  docs/performance.md are updated in this change; the old number stays reachable with `--bf16-storage checkpoint`.
- [Load time grows by the pack pass] → Measured at `227c106` for `lm_head` only (read-back 11.7-11.9 s against
  11.0-11.2 s); re-measured at this head with the down linears packed too, and reported in the PR.
- [`auto` hides that a linear could not be packed] → Each kept linear gets a plan note with the reason, and the plan
  lists what is packed; `bf12` remains available to make it an error.

## Migration Plan

Nothing to migrate: a run that needs the old default passes `--bf16-storage checkpoint`. Rollback is reverting the
CLI default to `checkpoint`; `auto` can stay as an option.
