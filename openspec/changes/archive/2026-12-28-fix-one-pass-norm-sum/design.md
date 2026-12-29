# Design

## Sum each step's squares first

A thread sees a stream in 80 steps of 8 elements. One sum per step and one over the steps is at most 7 + 80 roundings in a
row, plus one for the square and 3 for the four threads' sums: a relative error of at most about 91 x 2^-24 = 5.4e-6 in the sum
and half of that in the factor. This holds for every input, because all terms are positive. The old order allowed 640
roundings, 1.9e-5 in the factor.

Kahan summation would be tighter, but it needs three more operations per element and protection from fast math.

## Null pointers instead of guarded offsets

`row` and `pending` are null when their data does not exist. Every use already sits behind the same condition.
