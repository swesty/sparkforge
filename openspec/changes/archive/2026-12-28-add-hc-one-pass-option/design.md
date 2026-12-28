# Design

## D1. The product is linear, so the factor can wait

A stream's norm factor `f` is known only after its last element. For a down row `w`, decode computes
`sum bf16(c f + c f n) w`. The one pass computes `f sum bf16(c + c n) w`. In exact arithmetic the two are equal. In BF16 they
round different numbers, so they differ in the last bits. The kernel keeps every other rounding point of decode.

## D2. An option of the plan, not a switch at run time

`Plan::with_hc_one_pass` sets `one_pass` on the mixer's prefill plan and adds the shared memory for the factors and squares.
Only one version is generated, so `verify` checks what `generate` launches. The field is left out of `plan.json` when it is
off, so plans made without the option keep their bytes.

It is a method rather than a field of `PlanOpts`: only the command line sets it, and every other caller stays as it is.

## D3. The option fails instead of falling back

A model without a mixer prefill plan, or a block without the extra 2,560 bytes of shared memory, gives an error that names
the reason. A silent fallback would make a comparison run the shipped kernels twice.

## D4. The norm factors get their own limit

`verify` compared the factors with the limit for BF16 outputs, 1/64. A factor is f32 arithmetic on values that are already
rounded, with an error near 1e-7. Squares taken after the norm weights, and a sum taken before the BF16 rounding, stayed
under 1/64. The new limit is 1e-5, and both planted bugs now fail.

## Alternatives

- **Make the one pass the default.** Not on this evidence: it failed one rule of its own test.
- **Drop the kernel until the benchmark.** The benchmark needs both versions in one build.
- **Read the rows twice in one kernel to keep decode's rounding.** Measured slower, 9.57 ms a mixer.
