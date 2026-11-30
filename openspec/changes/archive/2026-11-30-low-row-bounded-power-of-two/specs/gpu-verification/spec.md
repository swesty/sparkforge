## MODIFIED Requirements

### Requirement: The low router row is finite or refused

`moe::low_row` SHALL use the smallest power of two, at least 1, whose product with x's largest entry reaches 2 x bound, chosen by exact comparison. It SHALL return an error unless x is finite and not all 0, the bound is a finite number, and that weight and its logit are finite. It SHALL return on every input, including a finite bound for which 2 x bound, its ratio to x, or a doubling of the power of two overflows f64.

#### Scenario: A bound past BF16
- **WHEN** x is [1.0] and the bound is 2^127
- **THEN** `low_row` returns an error, not an infinite weight

#### Scenario: A bound just above a power of two
- **WHEN** x is [1.0, 2^-42] and the bound is 1024 + 2^-42
- **THEN** the weight is -4096

#### Scenario: A bound past f64
- **WHEN** x is [1.0] and the bound is f64::MAX, or x is [0.5] and the bound is 2^1022, or x is [1.0] and the bound is 2^1022 (1 + 2^-52)
- **THEN** `low_row` returns an error promptly instead of looping
