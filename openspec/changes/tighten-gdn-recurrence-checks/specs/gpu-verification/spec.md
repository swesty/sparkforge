## MODIFIED Requirements

### Requirement: The GDN recurrence check cannot pass on a partial or misaligned run

Every sampled state drift SHALL count toward the `gdn_recurrence` pass, not only the last. Each step's input row SHALL be packed 16-byte aligned. Nine single steps SHALL start from crafted inputs, each run into a second slot whose source stays untouched and then in place, and match the reference. A plan with a GDN layer whose `gdn_recurrence` kernel is missing SHALL fail `verify`.

#### Scenario: An early state error fails the check
- **WHEN** the drift after step 1 exceeds 1/64 but the outputs and the drift after step 1,000 are within it
- **THEN** the `gdn_recurrence` row fails

#### Scenario: Crafted states
- **WHEN** the single steps run from a 2^126 state with `a = 64`, from a row of 2^24 and 2^-4 whose 2^24 term the update cancels, and from a 2^80 state
- **THEN** each output and state is finite and within 1/64 of the reference, including the nonzero output that the small term and the large outputs give

#### Scenario: Crafted overflow triggers
- **WHEN** the single steps run with q[0] = 2^64, with k[0] = 2^64 (v = 1, beta = 1), and with A_log = 128 and a = -128
- **THEN** each output and state is finite and within 1/64 of the reference in both slots, and a kernel with an unscaled L2 norm or the product gate fails

#### Scenario: Crafted gate inputs
- **WHEN** the single steps run with a = dt_bias = 2^127 and A_log = -89, with a = -2^100, dt_bias = -1 and A_log = 2^100, and with a = -inf, A_log = 128 and a unit key
- **THEN** each state is within 1/64 of the reference (exp(g) about 0.469, 0.692 and 1, the last with h[0] updated to about 0.5000005) in both slots, and a kernel that sums a + dt_bias in FP32, or whose two-sum turns an infinite a into NaN, fails

#### Scenario: A missing recurrence kernel
- **WHEN** the plan has a Gated DeltaNet layer but `gdn_recurrence` is not a generated, loaded kernel
- **THEN** `verify` fails with an error naming `gdn_recurrence`

## ADDED Requirements

### Requirement: Every separate recurrence destination is written

Before each `gdn_recurrence` launch into a separate destination, in the single steps and in step 1 of the long run, `verify` SHALL fill that state with a NaN sentinel and the output with BF16 NaN, and SHALL fail if any state element still holds the sentinel afterwards.

#### Scenario: A skipped store into the second slot
- **WHEN** a kernel does not store the zero-valued elements of the updated state when the two state pointers differ
- **THEN** `verify` fails, reporting the elements left unwritten

### Requirement: A second slot's source is compared bit for bit

When `gdn_recurrence` runs into a separate destination, in the single steps and in step 1 of the long run, `verify` SHALL compare the source state with its initial contents bit for bit, so a write that keeps the value but changes the bits (such as -0.0 over +0.0) fails.

#### Scenario: A sign flip on a zero source element
- **WHEN** a kernel writes -0.0 over a +0.0 element of the source while storing the correct destination and output
- **THEN** `verify` fails, reporting the source as written
