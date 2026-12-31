# Design

## Context

`DecodeProgram::add_mtp_head` binds the head and argmax of every one-row MTP pass: draft 1's head after the catch-up,
drafts 2 to k, and the one-row tail of the MTP prefill. The verify pass and the plain step bind their own heads.
`Plan::with_draft_head` plans the copy; the loader can build it (`load_plan::nvfp4_buffers`), but only
`load-weights --draft-head` asks it to.

## Decisions

### D1: The plan decides, not the binder

`add_mtp_head` uses the copy exactly when the plan has it. `generate` adds it to the plan with the option on. Alternative:
a flag through `bind_speculation`, as index sharing has. Rejected: the kernel, its bytes and its workspace already
follow from the plan, and a flag could disagree with it.

### D2: Bound buffers ask the loader for the copy

`engine::weights::assemble` already turns a bound `<tensor>.bf12` into the 12-bit form. A bound `<tensor>.nvfp4` asks for
the copy the same way, except that the matrix's own buffer stays: the copy is lossy and the full head still reads the
matrix. With the option off nothing binds the copy, so the load is today's byte for byte.

### D3: A split head gets its own workspace

Flash Next's head has one split and needs no workspace. A small vocabulary makes a head with several (the tiny test
model has 4), which needs partial sums and counters. They go in the arena under their own names, so admission counts them.

### D4: On by default, falling back with a reason

The copy cannot change greedy output, only which drafts are accepted, so the faster setting is the default if the
measurement supports it. A model whose head is tied or already quantized cannot have the copy; `generate` prints why and
uses the full head, because the user asked for speculation, not for the copy. `--mtp-draft-head on` behaves the same.

**Settled 2026-12-30: on.** On the 8 prompts at `55547ff` the copy takes a round from 75.3 to 64.6 ms and decode from 42.59 to 49.52 tok/s,
with 3.010 tokens a round against 3.004 (sparkforge-probes `runs/2026-12-30-SHA-1484-*`).

## Risks

- **Fewer accepted drafts cost more than the reads save.** Measured on the 8 prompts, both heads in one session, before
  the default is settled.
- **Longer load.** The matrix is read again and quantized. The load times of both settings are recorded.
