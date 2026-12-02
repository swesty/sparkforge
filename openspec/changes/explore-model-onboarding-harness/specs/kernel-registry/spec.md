# Spec Delta

## Purpose

Keeps kernels that passed the judge as reviewed CUDA source in the repository, so one run's accepted kernel can be another run's starting point, while every recorded number is re-checked on the machine that uses it.

## ADDED Requirements

### Requirement: Registry entries are keyed by target, op class, format and shape

Each entry in `registry/` SHALL be identified by its target (`sm_121a`), op class, weight format and fixed shape tuple, and SHALL hold the kernel's CUDA source or generator parameters, the judge record that accepted it (verify result, microseconds, GB/s, host, driver, CUDA and harness versions) and its provenance (model, run id, coding model).

#### Scenario: Lookup
- **WHEN** a plan needs an NVFP4 decode GEMV of a given shape on `sm_121a`
- **THEN** the registry returns every entry with that target, op class, format and shape, and no other

#### Scenario: Entry missing provenance
- **WHEN** an entry has no run id or coding model
- **THEN** the registry check in `cargo test` fails, naming the entry

### Requirement: The registry holds source, never binaries

An entry SHALL contain source or generator parameters only. A cubin, PTX file or other compiled artifact in `registry/` MUST fail the registry check.

#### Scenario: Cubin committed
- **WHEN** a `.cubin` file is added under `registry/`
- **THEN** the registry check in `cargo test` fails, naming the file

### Requirement: Recorded numbers are never trusted

Before a run uses an entry, the local judge SHALL compile it, verify it and time it on that machine, in a candidate container (model-onboarding), never on the host. An entry that fails locally SHALL NOT be used, and the run SHALL record why.

#### Scenario: Passes in its record, fails here
- **WHEN** an entry's record says it passed but local verify fails
- **THEN** the run doesn't use it and the ledger names the entry and the failing check

### Requirement: An entry replaces generated code only when it is faster here

Among the entries that pass locally, the fastest SHALL be used, and only when its local time beats the kernel sparkforge generates for the same key.

#### Scenario: Generated kernel is faster
- **WHEN** the only passing entry is slower on this machine than the generated kernel
- **THEN** the generated kernel is used and the ledger records both times

### Requirement: Registry use is a run parameter

`harness.toml` SHALL say whether a run consults the registry. When it doesn't, the run SHALL use only generated kernels and the agents' own.

#### Scenario: Registry off
- **WHEN** a run starts with the registry turned off
- **THEN** no registry entry is compiled or used, and the report says so

### Requirement: A run writes accepted kernels as candidate entries

For each kernel an accepted engine uses that has no registry entry, a run SHALL write a candidate entry in its run directory in the registry's format. Adding it to `registry/` SHALL be an ordinary reviewed pull request.

#### Scenario: New op class accepted
- **WHEN** a run is accepted with a new sliding-window attention kernel
- **THEN** the run directory holds a candidate entry for it that passes the registry check
