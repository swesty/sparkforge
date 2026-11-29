## 1. Fixtures

- [x] 1.1 Shared gate/up tail inputs at K 1 and K 2, so the fixtures fit one 64-wide hidden tile.
- [x] 1.2 `fp4::Operands::expert`, and routed tail fixtures built from expert 0 alone.

## 2. Verification

- [x] 2.1 Host test: a one-expert copy has one expert's codes, scales and global scales for 1, 3 and 10 source experts, packs and references as that expert does in the bank.
- [x] 2.2 GB10: `verify --bench` passes for Flash Next, every tail check runs on a hidden-64 `MixedFused` plan, and the shared-narrowing mutation still fails.
