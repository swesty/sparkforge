## ADDED Requirements

### Requirement: A mixer can leave its streams to the next one

`hc_prefill_combine_down_skip` SHALL be the one pass without the store of the combined streams. The next mixer SHALL then take the streams that this one read and, as its held block output, the output that was pending here, if any. `hc_prefill_combine_down_two` SHALL add the held output and then the mixer's own, rounding to BF16 after each. Every output of both mixers SHALL have the bits that it has when both store their streams.

#### Scenario: Two mixers at 16K
- **WHEN** 16,384 tokens go through two mixers and the first has no place for its streams
- **THEN** both mixers' factors, activated rows, injections and outputs, and the second's combined streams, equal those of two mixers that both store them, bit for bit

#### Scenario: No pending output at the first mixer
- **WHEN** the first of the two mixers has no pending block output
- **THEN** the second adds only the first's output, and the bits are equal

### Requirement: The up kernels can add the pending block output

`hc_prefill_up` and `hc_prefill_up_mx8` SHALL take a pending block output that is not yet in the streams they read, and add it with the rounding of `hc_prefill_combine_down`. Without one they SHALL use the streams as they are.

#### Scenario: A mixer that stored no streams
- **WHEN** the up kernel of such a mixer reads the streams that its down kernel read, and the block output pending there
- **THEN** its output equals the one made from stored combined streams, bit for bit

### Requirement: Mixer calls check what a skipped store needs

The host calls SHALL refuse, before any launch, the exact kernels without a place for the combined streams or with a held block output, and a held block output without a pending one or without a place for the streams. A held output's buffers SHALL be checked for size, alignment and overlap as the pending output's are.

#### Scenario: Exact kernels without room for the streams
- **WHEN** a mixer call for the exact kernels names no buffer for the combined streams
- **THEN** the call fails and says that the exact kernels store them at every mixer

## MODIFIED Requirements

### Requirement: The default mixer down kernel applies the norm factor after the product

In a plan with the one pass, `hc_prefill_combine_down` and its two other forms SHALL replace `hc_prefill_combine` and `hc_prefill_down`. They SHALL write the same norm factors as the combine and, unless the next mixer makes them again, the same combined state. They SHALL multiply `bf16(c + c w)` by the down rows, `c` the combined stream and `w` the norm weight, and scale each stream's sum by that stream's factor. Every other rounding point SHALL be the down kernel's.

#### Scenario: Source of the default
- **WHEN** Flash Next's source is generated without an option
- **THEN** it has the three forms of the one pass, the up kernels and the unpack or repack kernel that its storage needs, and neither the combine nor the down kernel

#### Scenario: Two runs
- **WHEN** the same chunk runs twice through the one pass
- **THEN** the outputs are bitwise equal
