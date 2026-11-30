## 1. Verification

- [x] 1.1 Fill each separate destination state with the sentinel NaN and each output with BF16 NaN before the launch (crafted steps and step 1 of the long run); fail on any element still holding the sentinel, and report the count.
- [x] 1.2 Give the "-inf gate input" crafted step and its host test a unit key, checked against the updated state.
- [x] 1.3 Run the "-inf gate input" step and its host test at A_log = 128 (where the fork's product is NaN) and limit the fork comparison in the scenario, README and comments to a finite exp(A_log).
- [x] 1.4 Pass every output error to `recurrence_err` separately, so a NaN in the long run's error is not dropped by `f64::max` next to the crafted steps'; host checks in both orders.
- [x] 1.5 Compare a second slot's source with its initial state bit for bit (crafted steps and step 1 of the long run); a kernel that writes -0.0 over a +0.0 source element fails on GB10.

## 2. Gate

- [x] 2.1 Decide the softplus side from both parts of the exact x in `gdn::decay`, the kernel and the f32 test model; host checks at exactly 20 and -20 and just past each.
- [x] 2.2 Form the reference's exact sum from the inputs while it is finite in f64 (the halves only where it overflows); host checks with the smallest f64 subnormal at 20 and -20, and with a finite sum whose two-sum step overflows (decay 1, not NaN).
- [x] 2.3 Check the f32 gate model's side directly at exactly ±20 and just either side of each, so dropping a tie-breaker fails.

## 3. GB10

- [x] 3.1 A kernel that skips zero-valued stores into a second slot fails `verify`; the kernel passes `verify --bench` within the 35 µs bar, with registers and spills reported.
