# Design

## D1. Compare with the ordered output, not the reference

The atomic path's bound needs the f32 rows it added. The ordered run stores exactly those rows, and the check already
runs it over the same preset and intermediate. So the chain is: ordered against f64 at 1/64 (sampled), atomic against
ordered within the adds' bound (every value). A wrong product fails the first link, a lost, doubled or misplaced add the
second.

The rows are read from the ordered repeat, which runs over NaN sentinel rows, so a row the ordered path never wrote has no
bound and fails.

## D2. Every token and column

The bound allows (nz + 1) half-steps at a cap on every running sum, up to about 1.4 where outputs reach 27 to 40. In one
column it therefore cannot see a small lost add: for the seed 6 value, a lost row of 0.93 stays inside it. Over a row's
2,560 columns the largest contributions do not: the run that skips one row reads 10 to 17 times the bound at the three
chunk sizes. The old check sampled 16 columns (4 above 4,096 tokens) of most tokens, and missed that row at two of them.

## D3. Alternative not taken: every reachable value

The set of values the adds can leave in any order is computable (by subset of rows added, 1,024 subsets), and is exact
where the bound is not. The probe used it to settle the seed 6 value and found 0 of 23,040 values unreachable per chunk.
It is not in `verify`: the bound already catches a lost row, the whole-layer check uses it, and one rule for both is
simpler to state in the spec.
