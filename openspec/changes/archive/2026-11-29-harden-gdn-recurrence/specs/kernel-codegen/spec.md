## MODIFIED Requirements

### Requirement: The GDN recurrence follows the fork's gated delta rule

`gdn_recurrence(in, A_log, dt_bias, norm_w, state_in, state_out, y)` SHALL run one CTA per value head: L2-normalize q and k (eps 1e-6 inside the root), scale q by DK^-1/2, set `g = -exp(A_log) softplus(a + dt_bias)` (linear above 20) and `beta = sigmoid(b)`, step the FP32 state as `h = exp(g) h; h += beta (v - h k) k^T`, write `o = bf16(h q)`, then `y = bf16(o rstd w sigmoid(z))`. The state pointers MAY alias.

#### Scenario: Flash Next recurrence
- **WHEN** Flash Next is emitted
- **THEN** `gdn_recurrence` has grid (48, 1, 1), 512 threads and no dynamic shared memory

#### Scenario: The residual comes from the decayed state
- **WHEN** one step runs from a prior state of 1 along the key, with v = 0 and a = b = A_log = dt_bias = 0 (decay and beta both 1/2)
- **THEN** that state element becomes 1/4 (0.2500002 for a unit key, where the L2 eps shows), as the fork's packed decode kernel gives (vLLM `0.1.dev21553+gab86b7073`, `fused_recurrent.py` lines 331-335), not the 0 a residual from the prior state gives

## ADDED Requirements

### Requirement: The GDN recurrence's norms and gate stay finite

When a warp's largest |q| or |k| is 2^57 or more, `gdn_recurrence` SHALL scale it by an exact 2^-e before squaring and add eps 2^-2e inside the root. It SHALL form g as `-exp(A_log + log softplus(x))` (log x above 20, x below -20), with x = a + dt_bias kept exact and unoverflowed. Elsewhere the result SHALL match the plain form. The delta-rule update stays plain FP32.

#### Scenario: Huge q, k and gate inputs
- **WHEN** q[0] = 2^64, or k[0] = 2^64, or A_log = 128 with a = -128
- **THEN** the output and the state are finite and match the f64 reference, where an unscaled norm gives 0 and the product exp(A_log) softplus gives NaN

#### Scenario: Gate inputs past or below FP32's reach
- **WHEN** a = dt_bias = 2^127 with A_log = -89, or a = -2^100 and dt_bias = -1 with A_log = 2^100
- **THEN** exp(g) is about 0.469 and 0.692, where an FP32 sum a + dt_bias gives 0 (an infinite x) and 0.368 (the -1 lost before A_log cancels a)

#### Scenario: Infinite gate input
- **WHEN** a = -inf with finite A_log and dt_bias
- **THEN** exp(g) is 1 and the state is unchanged, as the fork's product gives it (softplus(-inf) = 0), not NaN
