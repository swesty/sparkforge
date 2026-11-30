## MODIFIED Requirements

### Requirement: The GDN recurrence's norms and gate stay finite

When a warp's largest |q| or |k| is 2^57 or more, `gdn_recurrence` SHALL scale it by an exact 2^-e before squaring and add eps 2^-2e inside the root. It SHALL form g as `-exp(A_log + log softplus(x))` (log x above 20, x below -20), with x = a + dt_bias kept exact and unoverflowed. Elsewhere the result SHALL match the plain form. The delta-rule update stays plain FP32.

#### Scenario: Huge q, k and gate inputs
- **WHEN** q[0] = 2^64, or k[0] = 2^64, or A_log = 128 with a = -128
- **THEN** the output and the state are finite and match the f64 reference, where an unscaled norm gives 0 and the product exp(A_log) softplus gives NaN

#### Scenario: Gate inputs past or below FP32's reach
- **WHEN** a = dt_bias = 2^127 with A_log = -89, or a = -2^100 and dt_bias = -1 with A_log = 2^100
- **THEN** exp(g) is about 0.469 and 0.692, where an FP32 sum a + dt_bias gives 0 (an infinite x) and 0.368 (the -1 lost before A_log cancels a)

#### Scenario: Infinite gate input
- **WHEN** a = -inf with finite A_log and dt_bias, including A_log = 128
- **THEN** exp(g) is 1 (softplus(-inf) = 0), not NaN: the decay leaves the state as it was and the delta update still applies, so from h[0] = 1 with a unit key, v = 0 and beta = 1/2, h[0] becomes about 0.5000005. The fork's product exp(A_log) softplus(x) gives the same 1 only while exp(A_log) is finite in FP32; at A_log = 128 it is inf x 0 = NaN

## ADDED Requirements

### Requirement: The GDN gate's softplus side follows the exact input

`gdn_recurrence` and the f64 reference SHALL hold x = a + dt_bias exactly as k (s + t) and take the log x side when s > 20 / k, or s = 20 / k and t > 0, and the x side when s < -20 / k, or s = -20 / k and t < 0. The kernel uses the FP32 halves (k = 2). The reference uses the inputs (k = 1) while the sum and its low part are finite in f64, so a subnormal dt_bias is not halved to zero, and the halves where either overflows.

#### Scenario: Gate input just past 20
- **WHEN** a = 20 and dt_bias = 2^-60, so the sum s rounds to exactly 20 and t = 2^-60
- **THEN** the reference takes the log x side, and with dt_bias = 0 (x exactly 20) the general side

#### Scenario: Subnormal gate offset at 20
- **WHEN** a = 20 and dt_bias is the smallest positive f64 subnormal (2^-1074), whose half rounds to 0, or a = -20 and dt_bias is its negative
- **THEN** the reference takes the log x side, and the x side

#### Scenario: Gate input just past -20
- **WHEN** a = -20 and dt_bias = -2^-60, with A_log = 20
- **THEN** the reference takes the x side, and with dt_bias = 0 the general side
