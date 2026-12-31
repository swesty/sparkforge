## 1. Scale bytes (fp:6620304c087c)

- [x] 1.1 `repack::s0e5m3_is_normal` accepts only 0x48..=0xbe
- [x] 1.2 Test: all 256 bytes, and the layer check refuses 0xbf and 0xff in `gate_up.scale` and `down.scale`

## 2. Route files (fp:5c9bf3497da3, fp:fa216e44fe37)

- [x] 2.1 `parse_routes` refuses a token with one expert in two slots and a non-finite routing weight, sharing the distinct-expert check with `RouteTable::build`
- [x] 2.2 The MoE-layer check reads its route files before it generates the random layer
- [x] 2.3 Tests: a repeated expert at token 0 and at token 4,500, and NaN and infinite weights, refused when parsed; chunks of 4,095- and 16,385-token files

## 3. Scale-zero blocks in the gate_up check (fp:fec323f76ad2)

- [x] 3.1 `intermediate_excess_counted` requires zero codes in a block of scale byte 0 and compares its references with 6 x 2^-10 x `input_scale`
- [x] 3.2 Test: the review's two blocks, with whole and partial columns, and code 7 in a column that is not sampled (fp:5bc270d33879)

## 4. Bench rotation for any block order (fp:c59c0b7bd307)

- [x] 4.1 `bench_stage_copies` takes the plan and counts copies per timed stage from its launches (`bench_stages`, `order_free_copies`); `MoePrefillPlan::down_groups` names the N groups
- [x] 4.2 Test: at 4K and 16K, a slice-by-slice simulation for 1, 10, 82, 83, 200, 436 and 512 experts and a launch-by-launch one for every count from 1 to 512, where each timed iteration reads one copy (fp:1140edae93e1) and only the launches between two runs of one launch count, and the review's 83-expert case under the old count (fp:880c2e7daeeb)

## 5. Launchable layers (fp:f8864aaf1bf1)

- [x] 5.1 Confirm the existing fix: `Grouped::bind` and the layer preflight call `check_allocations`, which refuses a layer not from `read_back` (`ee43c07`, `c8028fe`; GPU tests in `tests/moe_layer_prefill_gpu.rs`)

## 6. Verification

- [ ] 6.1 `cargo test`, `cargo check --features cuda` and `openspec validate --all --strict`
- [ ] 6.2 `verify configs/qwen3.8-flash-next-nvfp4.json --moe-routes <routes> --bench` passes on spark-5
