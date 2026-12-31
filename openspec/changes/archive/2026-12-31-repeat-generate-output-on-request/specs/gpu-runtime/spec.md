## ADDED Requirements

### Requirement: Generate can repeat its output exactly

With `--repeatable`, runs of the same build, prompt and options on one machine SHALL give the same output ids, above temperature 0 with the same `--seed`. `generate` SHALL then add the routed experts' rows of every prompt chunk in a fixed order, with or without `--mtp` or `--drafter`. Without the option it SHALL keep the faster order, whose output can differ between runs.

#### Scenario: Same prompt twice
- **WHEN** `generate --repeatable` runs a chunked prompt twice in separate processes with the same options, greedy, sampled with one seed, or with `--mtp` or `--drafter`
- **THEN** both runs print the same output ids

### Requirement: The repeatable option is admitted and refused before the load

Admission SHALL count the memory that `--repeatable`'s fixed order needs before any weight is copied. The option SHALL be refused for a dense model, with `--token-by-token` and with `--serve-steps`.

#### Scenario: Memory of the fixed order
- **WHEN** a Flash Next prompt of 16,384 tokens is planned with `--repeatable`
- **THEN** the chunk's MoE scratch grows by 163,840 F32 rows of 2,560 values, 1,677,721,600 bytes, and admission counts them

#### Scenario: Token by token
- **WHEN** `generate` is given both `--repeatable` and `--token-by-token`
- **THEN** it fails naming the two options, before any weight is loaded
