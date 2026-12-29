# Proposal

## Why

Code review of the optional one-pass mixer kernel, `hc_prefill_combine_down`, found two weak spots:

- Each thread adds 640 squares of a stream one by one. Next to a large running sum, small squares can all round away. For 16
  at elements 0, 8, 16 and 24 of a stream and 1/256 elsewhere, arithmetic gives a norm factor error of 1.90e-5. The limit is
  1e-5.
- It computes the addresses of rows past the chunk, and of the pending block output when there is none. It does not read
  them, but computing them is undefined behavior.

A full accuracy benchmark is about to decide whether this kernel becomes the default, so it should run on the final form.

## What Changes

- **Codegen:** the one-pass kernel adds each step's 8 squares first and then the steps, and forms a pointer only for data that
  exists. Without `--hc-one-pass`, every generated file stays byte-identical.
- **Verify:** both mixer versions run on the reviewer's state, for one token and for a second token tile of one row, in buffers
  of exactly that size.

## Non-goals

- Where the norm factor is applied, and which version is the default.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `gpu-verification`: the state with lost small squares, and buffers of exactly the chunk's size.

## Impact

- `src/codegen.rs`, `src/verify/hc_prefill.rs`, `knowledge/playbooks/hyperconnection.md`.
