## 1. Kernel

- [x] 1.1 Scale q and k by an exact 2^-e (and eps by 2^-2e) when a warp's largest element reaches 2^57.
- [x] 1.2 Form g as `-exp(A_log + log softplus(x))`, log softplus(x) = log x above 20 and x below -20, from an exact, unoverflowed a + dt_bias (halves and a two-sum, no low part for an infinite x); the same in the f64 reference.
- [x] 1.3 Scope the finiteness claim (kernel comment, README, spec) to the norms and the gate.

## 2. Verification

- [x] 2.1 Crafted steps for a 2^64 q, a 2^64 k, A_log = 128 with a = -128, a = dt_bias = 2^127 with A_log = -89, and a = -2^100, dt_bias = -1 with A_log = 2^100, and a = -inf; every crafted step into a second slot, then in place.
- [x] 2.2 Host tests: the residual from the decayed state against the fork's values, the reference under the three triggers, the summed gate against the product on ordinary inputs, and the kernel source.
- [x] 2.3 GB10: the old kernel fails the new steps; the new kernel passes `verify --bench` within the 35 µs bar, with registers and spills reported.
