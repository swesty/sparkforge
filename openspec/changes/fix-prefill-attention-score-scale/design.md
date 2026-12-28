# Design

## Unscaled query in FP16

The normalized and rotated query components are BF16 values. FP16 has more mantissa bits (10 against 7) and holds magnitudes
up to 65,504; a normalized component is at most `16 * (1 + weight)`. Components below about 2^-17 lose bits in FP16, as they
did before. The products still go through `mma.sync` with FP16 inputs and an FP32 accumulator, so the only added work is one
FP32 multiply per score.

## Accepted key codes

A key code comes from `x * cos + opposite * sin`, each factor rounded to BF16 first. The device forms the norms in FP32, so a
norm within a few FP32 steps of a BF16 tie may round the other way than the f64 reference. If the two products nearly cancel,
that one BF16 step moves the E4M3 code by several.

Widening the limit to two or more steps would let real errors through. Instead the check computes the codes that the other
rounding of each factor gives, and accepts only those exact codes. The factor counts as next to a tie within 8 FP32 steps for a
norm and 1 for a sine or cosine. The one-step limit for every other value stays.

## Rejected

Forming the reference in FP32 as the kernel does: the check would then repeat the kernel's own rounding and could not find
an error in it.
