## 1. Implementation

- [x] 1.1 Implement the bounded io_uring reader and checkpoint-validated planar gather with serial fallback.
- [x] 1.2 Use the reader in disk-mode timing and support a gather-only GB10 run.

## 2. Verification

- [x] 2.1 Check row ordering, checkpoint mutation and the Linux reader against serial output. Run host tests and CUDA checks.
- [x] 2.2 Exercise the implemented reader and upload on spark-5.

On spark-5 (GB10, driver 580.178.04, CUDA 13.0.88), the Linux regression ran with io_uring required. The gather-only CLI used checkpoint 6909a5bed089 and depth 256. Five-token gather plus upload took 1.055 ms on the first sample, 0.130 ms on its repeat, and 0.752 ms on a different seed. These smoke samples did not control cache residency. The vLLM container stayed up.
