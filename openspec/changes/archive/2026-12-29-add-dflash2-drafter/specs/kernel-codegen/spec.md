## ADDED Requirements

### Requirement: The draft head's kernels can overlap the kernel before them

Every `gemv_lm_head_draft` kernel SHALL wait for the kernel launched before it and SHALL load no activation ahead of that
wait, so a draft pass may launch the two overlapped. The source of every other NVFP4 GEMV SHALL NOT change.

#### Scenario: Overlapped launch
- **WHEN** Flash Next is generated with `--draft-head` and widths 2 to 7
- **THEN** all seven `gemv_lm_head_draft` kernels are listed among the kernels that wait, and their activations are neither
  `__restrict__` nor read with `__ldg`

### Requirement: Drafter kernels load nothing the pass writes before they wait

Every drafter kernel of a round SHALL wait for the kernel launched before it. A parameter that an earlier kernel or the
engine writes SHALL NOT be declared `__restrict__` for reading, since the compiler may then move its load above the wait.
Weights MAY be. The source of the target's kernels made from the same templates SHALL NOT change.

#### Scenario: Generated signatures
- **WHEN** the Flash Next drafter's module is generated
- **THEN** the only `const T* __restrict__` parameters of its waiting kernels are weights
