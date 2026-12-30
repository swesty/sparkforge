## 1. Spec

- [x] 1.1 Split the requirement and its second scenario in the `weight-loading` delta
- [x] 1.2 Check that every statement and scenario case of the old requirement is still present
- [x] 1.3 `openspec validate split-speculative-admission-requirement --strict` passes

No kernel changes, so there is no `sparkforge verify --bench` run.

## 2. Close out

- [x] 2.1 `openspec archive split-speculative-admission-requirement`, then `openspec validate --specs --strict` passes
