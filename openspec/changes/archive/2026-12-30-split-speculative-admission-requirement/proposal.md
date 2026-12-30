# Split the speculative admission requirement

## Why

`openspec validate --specs --strict` fails on `main`: "Speculative decode admits its extra state" in `weight-loading`
is 614 characters, over OpenSpec's limit of 500. The requirement states two behaviors, which is why it is long.
Every later change that runs the strict check sees a failure it did not cause.

## What Changes

- "Speculative decode admits its extra state" keeps what admission covers when speculation runs, and the refusal.
- A new requirement, "Speculation is settled before admission", takes the sentence about the PLE table on disk.
- The scenario "Room for plain decode but not for speculation" is split the same way.

No behavior changes. The expected effect on decode and prefill is none, and no kernel or engine code is touched, so
there is no GB10 run.

## Non-goals

- Any change to the engine or to what admission counts.
- Running the strict check in CI.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `weight-loading`: one requirement about speculative admission becomes two, with the same content.

## Impact

`openspec/specs/weight-loading/spec.md` only.
