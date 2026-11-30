## MODIFIED Requirements

### Requirement: The GDN gate's softplus side follows the exact input

`gdn_recurrence` and the f64 reference SHALL hold x = a + dt_bias exactly as k (s + t) and take the log x side when s > 20 / k, or s = 20 / k and t > 0, and the x side when s < -20 / k, or s = -20 / k and t < 0. The kernel uses the FP32 halves (k = 2), formed, summed and compared with subnormals kept under fast math. The reference uses the inputs (k = 1) while the sum and its low part are finite in f64, and the halves where either overflows.

#### Scenario: Gate input just past 20
- **WHEN** a = 20 and dt_bias = 2^-60, so the sum s rounds to exactly 20 and t = 2^-60
- **THEN** the reference takes the log x side, and with dt_bias = 0 (x exactly 20) the general side

#### Scenario: Subnormal gate offset at 20
- **WHEN** a = 20 and dt_bias is the smallest positive f64 subnormal (2^-1074), whose half rounds to 0, or a = -20 and dt_bias is its negative
- **THEN** the reference takes the log x side, and the x side

#### Scenario: Subnormal BF16 gate offset in the kernel
- **WHEN** a = 20 and dt_bias = 2^-130, a BF16 value whose FP32 half is subnormal and would be flushed to 0 by fast math, or a = -20 and dt_bias = -2^-130
- **THEN** the kernel's low part t is 2^-131 (or -2^-131) and it takes the log x side (or the x side), not the general side

#### Scenario: Gate input just past -20
- **WHEN** a = -20 and dt_bias = -2^-60, with A_log = 20
- **THEN** the reference takes the x side, and with dt_bias = 0 the general side
