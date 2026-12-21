# Spec Delta

## ADDED Requirements

### Requirement: A 12-bit matrix is laid out for the kernel that reads it

Each matrix stored in the 12-bit form SHALL use the row layout of the kernel bound to it, by lane (the layout the
12-bit GEMV reads) or by thread, fixed when the buffers are planned. The row table and the escape table SHALL be
the same in both layouts.

#### Scenario: The layouts differ only in where a row's bytes sit
- **WHEN** one matrix is packed by lane and by thread
- **THEN** the two row tables and the two escape tables are equal

#### Scenario: The HyperConnection matrices of Flash Next
- **WHEN** a load plan is built for a decode program whose down kernels are bound in the 12-bit form
- **THEN** each mixer's `input_mix_weight_down.weight` and `block_inject_weight.weight` become three buffers each in the by-thread layout, sized from their headers, and `lm_head.weight` keeps the by-lane layout

#### Scenario: A layout the unpacker was not given
- **WHEN** rows packed by thread are read back as if packed by lane
- **THEN** the read-back check fails

### Requirement: The by-thread layout keeps one thread's bytes together

In the by-thread layout a row of K weights SHALL be K / 32 threads, thread t owning the four 8-weight chunks t,
t + K/32, t + 2K/32 and t + 3K/32. The row SHALL hold thread t's 32 sign-and-mantissa bytes at offset 32 t (its
chunks in that order), then from offset K its 16 exponent bytes at 16 t (4 per chunk, element j of a chunk in bits
4 j). K SHALL be a multiple of 32 and at most 65,536.

#### Scenario: Round trip by thread
- **WHEN** a matrix holding zeros, negative zeros, subnormals, infinities, NaNs and every exponent is packed by thread and unpacked on the host
- **THEN** every element has its original 16 bits

#### Scenario: One thread's bytes are contiguous
- **WHEN** a row of 10,240 weights is packed by thread
- **THEN** it is 15,360 bytes, and the weights of thread t (columns 8 t, 2,560 + 8 t, 5,120 + 8 t and 7,680 + 8 t, 8 each) are the 32 bytes at 32 t and the 16 bytes at 10,240 + 16 t

#### Scenario: A width with no by-thread layout
- **WHEN** a row of 48 weights is packed by thread
- **THEN** packing is refused, naming the width
