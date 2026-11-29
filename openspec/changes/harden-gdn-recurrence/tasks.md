## 1. Kernel

- [x] 1.1 Scale q and k by an exact 2^-e (and eps by 2^-2e) when a warp's largest element reaches 2^57.
- [x] 1.2 Form g as `-exp(A_log + log softplus(x))`, log softplus(x) = log x above 20 and x below -20.

## 2. Verification

- [x] 2.1 Crafted steps for a 2^64 q, a 2^64 k and A_log = 128 with a = -128; every crafted step into a second slot, then in place.
- [x] 2.2 Host tests: the residual from the decayed state against the fork's values, the reference under the three triggers, the summed gate against the product on ordinary inputs, and the kernel source.
- [x] 2.3 GB10: the old kernel fails the new steps; the new kernel passes `verify --bench` within the 35 µs bar, with registers and spills reported.
