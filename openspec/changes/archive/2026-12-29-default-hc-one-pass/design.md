# Design

## The plan decides, not the command

`plan_hc_prefill` picks the version, so `emit`, `verify`, `generate` and the chunk runner follow it. A target whose blocks
lack the 2,560 extra bytes of shared memory gets the exact kernels and a plan note, as other fallbacks do.

## The exact kernels stay

They are needed as the fallback, and `verify --hc-exact` keeps them tested. A later question about the rounding can then be
answered by a comparison instead of a rewrite.

## What the accuracy test does not show

It rules out a drop as large as the limits, not every drop. Answers of either version also change from run to run: 12 of 30
(exact) and 9 of 30 (one pass) were the same text when asked again.
