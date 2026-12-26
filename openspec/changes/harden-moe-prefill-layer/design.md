## Context

These are the follow-ups to SHA-777 tracked in SHA-1333: codex cycle 6 on PR #163 (fp:bf4562fcc5bc, fp:3134d3edbb6d, fp:16a90adc4436, fp:c1a8b5550875, fp:7a8c23bab7ea) and cycles 3 and 4 on PR #165 (fp:c4f8653326f5, fp:95ee29570c53). Cycle 1 on this change's PR #171 added fp:65087a3a3e52, fp:56f2c6c795f6, fp:16557e21750a and fp:1c0fbcce5392.

## Decisions

**1. Mark the layer's provenance instead of restricting `check`.** `GroupedLayer::check` stays generic, because the host tests build layers from host buffers. The layer records whether its scales came from its own buffers. Only `read_back` sets that, and `check_allocations` (run by `preflight` and `Grouped::bind`) refuses any layer without it. A device layer built with `check` and a fabricated `read` therefore fails before the router launches, even when its sizes and addresses are true.

**2. An invalidated table reuses the unbuilt marker.** `rebuild` already sets the table's token count to 0 before it launches, so a failed build leaves a table no launch accepts. `invalidate` now does the same before its writes. `download` refuses a table of 0 tokens, and `Grouped::bind` already refuses it, because its shape must name the launch's tokens. `invalidate` becomes `pub(crate)`: only the verify helper's poisoning uses it.

**3. The tie check compares the extreme pair with the tie rule.** A selection is reachable within the bounds exactly when every selected expert s and unselected expert o allow s to rank above o: hi(s) > lo(o), or hi(s) = lo(o) with s < o (the device gives an exact tie to the lower id). Setting every selected logit to its upper end and every unselected one to its lower end is the most favourable case. So it is enough to check the selected expert with the lowest upper end, taking the highest id among equals, against the unselected one with the highest lower end, taking the lowest id among equals. The ends are the f32 values the device can hold: the largest f32 at or below l64 + bound and the smallest at or above l64 - bound, so two f64 ends that touch between two f32 values are no tie. When the selections differ, every interval end must be finite and every interval must hold an f32. The f64 routing and the comparisons both treat -0 and +0 as equal, so the routing gives their tie to the lower id as the device does.

**4. Zero scale means zero codes.** The quantizer writes scale byte 0 only for a block whose largest value is 0, and then every code is 0. `min_top_code` already gives 0 for byte 0; the stage now also requires the block's largest magnitude code to be 0 there.

**5. One route read.** `read_route_dir` reads every present route file once, checking its experts per token, and `layer_suite` passes those routes to the table check and the bench. The bench takes routes, not paths, so a file removed or replaced after the read changes nothing it times. The 48 files are 53 MB, small enough to hold. `BenchSums::new` returns an error for zero layers, so no path prints a sum over nothing.

**6. The accumulator scenario is limited to finite contributions.** Weight loading accepts shared weights up to 448 x 2^119, which can overflow f32 and make NaN from the layer's own arithmetic. The scenario now says what the overwrite guarantees: with finite contributions, the accumulator's previous contents do not reach the output. The closed-gate scenario likewise holds for a finite shared output, since sigmoid(-200) times NaN is NaN.

## Risks

- Decision 3 rejects a selection the old check passed only when interval ends touch exactly. Real logits with nonzero bounds almost never touch, so the real-weight check should report the same tie counts. Rounding the ends to f32 narrows each interval by less than one f32 step, and the device's own logit always lies inside it, so a selection the device made is never refused.
