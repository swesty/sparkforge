## 1. Code

- [x] 1.1 The prompt chunk plan carries the order of addition and counts its memory
- [x] 1.2 `generate --repeatable`, with or without `--mtp` or `--drafter`, and its refusals
- [x] 1.3 A GPU test that repeats speculative runs bit for bit and runs the command in separate processes

## 2. GB10 (spark-5)

- [x] 2.1 The GPU test passes
- [x] 2.2 The 30 repeat questions of SHA-1430 give the same tokens twice on the checkpoint
- [x] 2.3 The cold time to first token at 16,384 tokens, with and without the option

## 3. Close out

- [x] 3.1 Record the results in `README.md`, `docs/` and the playbooks
- [x] 3.2 `openspec archive repeat-generate-output-on-request`
