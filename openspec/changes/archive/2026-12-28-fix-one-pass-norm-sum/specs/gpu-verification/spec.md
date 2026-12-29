# Spec delta

## ADDED Requirements

### Requirement: Mixer prefill checks cover lost small squares and exact buffers

`verify` SHALL run the plan's mixer version, as a first, a combining and a final mixer, on states that hold 16 at elements 0, 8, 16 and 24 of every stream and 1/256 elsewhere. It SHALL do so for one token and for one token more than a down block owns, with input and output buffers of exactly those rows, and hold every stage to the limits of the other mixer checks.

#### Scenario: Squares added one by one
- **WHEN** a kernel adds a thread's 640 squares to one running f32 sum
- **THEN** its norm factor is off by about 1.9e-5 on the first mixer's state, and its row fails

#### Scenario: Both versions
- **WHEN** `verify` runs for Flash Next with and without `--hc-one-pass`
- **THEN** the rows for 1 and 129 tokens pass
