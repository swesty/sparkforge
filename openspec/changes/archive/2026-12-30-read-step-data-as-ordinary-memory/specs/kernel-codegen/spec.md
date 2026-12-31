## ADDED Requirements

### Requirement: Waiting kernels read step data as ordinary memory

A kernel in `Generated.pdl` SHALL NOT declare a buffer that a kernel of the step or round writes as `const T* __restrict__`, and SHALL NOT read one with `__ldg`, directly or through a helper. Both promise that the data is constant while the kernel runs. Weights, and tables written before the graph is launched, MAY use both.

#### Scenario: Declarations in every launch list
- **WHEN** Flash Next's decode, verify, state-select, speculation and MTP prefill launches are bound, in either BF16 storage
- **THEN** no waiting launch passes a buffer the step writes to a `const T* __restrict__` parameter

#### Scenario: Explicit constant loads
- **WHEN** the source of any config's waiting kernels and their helpers is read
- **THEN** every `__ldg` loads through a weight, scale or weight-table pointer

#### Scenario: A declaration put back
- **WHEN** `gdn_recurrence` declares its input `const bf16* __restrict__` again
- **THEN** the check names that kernel and parameter

## MODIFIED Requirements

### Requirement: Drafter kernels load nothing the pass writes before they wait

Every drafter kernel of a round SHALL wait for the kernel launched before it. A parameter that an earlier kernel or the
engine writes SHALL NOT be declared `__restrict__` for reading, since the compiler may then move its load above the wait.
Weights MAY be.

#### Scenario: Generated signatures
- **WHEN** the Flash Next drafter's module is generated
- **THEN** the only `const T* __restrict__` parameters of its waiting kernels are weights
