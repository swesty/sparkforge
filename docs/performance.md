# sparkforge performance: where it stands against vLLM

Last updated 2027-01-02. Every number below comes from a merged PR body, a Linear ticket comment, or a
saved run in the private `sparkforge-probes` repo (`runs/`, `SHA-<n>-*/`); the source is named next
to each table. Nothing here was re-measured when this page was written.

![Decode speed against vLLM](decode-vs-vllm.svg)

## 1. The short answer

**Conclusion.** On Qwen3.8 Flash Next at batch 1, sparkforge at `28d236a` is faster than vLLM in every comparison below. With the same DFlash2 drafter it
decodes six real tasks at 68.9 tok/s against 60.8 (13% faster), and the fleet's 8 A/B prompts at 70.0 against 60.9. Without speculation it is 11% faster at 4K, 32K and
128K. A cold 16K prompt reaches its first token in 2.56 s against 4.70 s, 1.83× faster. SHA-1621, merged after that series, takes it to 2.53 s (1.86×), which is still 1.69 times the project's 1.5 s target. vLLM's rates include HTTP
streaming and sparkforge's do not.

### The final series (SHA-914, 2027-01-02)

Measured on spark-5 at `28d236a` in one stop of the vLLM lane, 40 runs, greedy, the checkpoint's page cache dropped before each process. vLLM with DFlash2 is the engine spark-5
serves (7 drafts, fp8 KV cache), timed the day before over HTTP with a new `cache_salt` a request, so that no prompt came from its prefix cache. Every sparkforge figure is from runs that read
`gpu_shared: no` and `cpu_shared: no`, except the two marked †.

| decode with DFlash2, 384 tokens | sparkforge, tok/s | vLLM, median (range) | ratio | tokens a round, both | ms a round, both |
|---|---|---|---|---|---|
| code, 4,000 tokens | 72.6 | 57.1 (55.1 to 63.9) | 1.27× | 4.35, 4.11 | 60.0, 70.4 |
| arithmetic, 4,000 | 97.3 | 91.6 (87.8 to 93.0) | 1.06× | 6.28, 6.63 | 64.5, 72.1 |
| prose, 4,000 | 44.0 | 36.6 (35.8 to 37.9) | 1.20× | 2.25, 2.58 | 51.2, 69.9 |
| code, 16,000 | 56.8 | 53.7 (49.3 to 61.1) | 1.06× | 3.11, 3.80 | 54.9, 70.5 |
| arithmetic, 16,000 | 95.2 | 91.1 (86.4 to 96.3) | 1.05× | 6.18, 6.66 | 64.9, 72.5 |
| prose, 16,000 | 47.8 | 34.9 (33.7 to 39.4) | 1.37× | 2.47, 2.53 | 51.6, 70.3 |
| **mean of the six** | **68.9** | **60.8** | **1.13×** | | |
| the 8 fleet A/B prompts, mean | **70.0** (46.5 to 94.5) | 60.9 (2026-12-18) | 1.15× | 3.46, 3.60 | |

| decode without speculation, 256 tokens | sparkforge, tok/s | vLLM, MTP off | ratio |
|---|---|---|---|
| 4K | 31.6 † (31.56 and 31.58) | 28.33 | 1.11× |
| 32K | 31.3 † (31.25 to 31.42, 4 runs) | 28.15 | 1.11× |
| 128K | 30.5 (1 run) | 27.42 | 1.11× |

† **Cited as an agreed exception: all six runs say `cpu_shared: yes`.** Other programs used 1.6 to 2.2 cores in one 5 s reading of each run, within its first 10 s. Opening the
checkpoint takes the first 12 to 13 s, and the timed part comes more than a minute later (`gpu-samples.jsonl` and the `load:` lines in `output.txt`). Two more 4K runs (31.10 and 30.79 tok/s) had such
readings near their end too and are left out. So are three of the four 128K runs, which read 30.59 to 30.74.

| cold time to first token | 4K | 16K | 32K | 128K |
|---|---|---|---|---|
| sparkforge with DFlash2 (PLE table in GPU memory) | 0.85 s | 2.52 s | 5.01 s | 21.0 s |
| vLLM with DFlash2 | 1.62 s | 5.43 s | 10.58 s | 47.8 s |
| sparkforge without speculation (PLE table on disk) | – | 2,563 and 2,566 ms | – | 21.0 s |
| vLLM, MTP off | 1.22 s | 4.70 s | 9.62 s | not measured cold |

- **Where the DFlash2 lead comes from:** sparkforge's rounds are 10 to 27% shorter, mostly because it checks 2, 4, 6 or 7 drafts and vLLM always 7. At the same 7 drafts a round was about 4% shorter
  (67.9 against 70.9 ms, mean of the six tasks, sparkforge `5227b5e`). vLLM keeps more tokens a round on five of the six.
- **One task's ratio is uncertain.** The engines write different texts, vLLM's differ from run to run, and tokens a round depend on the text. sparkforge's figure is one run a task.
- **MTP and DFlash2 speeds on the repeated-passage prompts are not cited, for either engine.** sparkforge ends its answer to them after 30 to 45 tokens, as vLLM does at 4K when nothing stops it, and what
  follows is often one repeated token or a loop. Whether a drafter guesses the repeats decides the speed: `--mtp 3` at 4K read 24.10 and then 66.26 tok/s at one commit. None of the 14 task and A/B outputs ends early or loops. That also
  takes back the 43.0, 42.9 and 55.0 tok/s this page gave for vLLM's MTP with 4 drafts as its production recipe: at 128K two of the three runs looped, and the third read 38.1. spark-5 has served DFlash2
  instead of MTP since SHA-1585.
- **Memory:** the 128K prompt fits with the drafter loaded.

Sources: sparkforge-probes `SHA-914-final-bench/` (README, `results-28d236a.md`, `vllm-dflash2/`) and `runs/2027-01-02-SHA-914-final-*`.

### How plain decode got here

The comparison is on one DGX Spark (spark-5, GB10, driver 580.178.04, CUDA 13.0), the model
`Qwen3.8-Flash-Next-NVFP4`, greedy decoding, 256 output tokens, and the same pre-tokenized prompts for
both engines (one repeated 74-word passage, so it is a speed test, not a quality test). The vLLM side is
the fleet's engine (vLLM `0.1.dev21553+gab86b7073`, b12x kernels, fp8 KV cache, prefix caching) restarted with MTP off.

### Decode, tok/s

| | 4K context | 32K | 128K | source |
|---|---|---|---|---|
| vLLM + b12x, MTP off | 28.33 | 28.15 | 27.42 | probes `SHA-774-flash-next-runtime` §3 |
| sparkforge at SHA-774 (`d73117e`), no speculation | 17.42 | 17.24 | 16.89 | SHA-774 comment; probes §1 |
| sparkforge + SHA-915 QSA attention (`14be126`) | 28.81 | 28.65 | not re-measured | SHA-915 comment; probes §5 |
| sparkforge + SHA-915 + SHA-948 PDL (`45811d9`) | 29.88 at position 4096 | not run | not run | SHA-948 comment; probes `SHA-948-pdl` |
| sparkforge + 12-bit `lm_head` (`227c106`) | 31.1–31.3 | not run | not run | section 3; probes `SHA-916-decode-byte-budget/bf12-step` |
| sparkforge + 12-bit `lm_head` and HyperConnection down, the default (`bde21be`) | 31.5–31.8 (mean 31.64) | not run | not run | section 3; probes `SHA-916-decode-byte-budget/bf12-default` |
| `main` at `28d236a` | **31.6** † | **31.3** † | **30.5** | the final series above, with the note † |

How to read the table:

- **Direct observation:** with SHA-915 in place, sparkforge measured 28.81 and 28.65 tok/s against
  vLLM's MTP-off 28.33 and 28.15, which is 1.7% and 1.8% faster. The 103-token smoke prompt measured
  29.48 against 28.63 (3.0% faster).
- **Direct observation:** the default storage measured 31.47–31.78 tok/s at 4K in six runs. That is 11–12% faster than
  vLLM with MTP off (28.33). The two engines were timed in different sessions.
- **Caveat on the PDL row:** 29.88 tok/s is a separate A/B run (position 4096, 256 steps) on a build that
  also has the PDL switch. Its own PDL-off baseline measured 29.35 and 29.42, so the PDL gain is
  +0.5 tok/s (−0.56 ms per token), not the 1.1 tok/s difference from the 28.81 row.
- **Status:** the work behind every sparkforge row is merged. Each row but the last was timed before its pull request merged: `d73117e`
  (PR #68), `14be126` (PR #82), `45811d9` (PR #89), `227c106` (PR #151) and `bde21be` (PR #157, merged as `c5b9214`). See section 5.

### Time to first token (cold, no prefix-cache hits)

The final series above has the current figures. Before prompt chunks, `generate` fed each prompt token through the decode graph, which is now `--token-by-token`:

| prompt | vLLM, MTP off | vLLM, MTP on | sparkforge, token by token | source |
|---|---|---|---|---|
| 4K | 1.22 s | 1.38 s | 140 s | probes §2, §3, §5 |
| 16K | 4.70 s | 4.98 s | not run | probes §6 (SHA-914) |
| 32K | 9.62 s | 10.1 s | 1,129 s | probes §2, §3, §5 |
| 128K | not measured cold | not measured cold | about 2 h (7,585 s at `d73117e`) | probes §2, §3 |

The 128K row has no cold vLLM figure with MTP on or off; with DFlash2 it took 47.8 s (above). Both vLLM runs at 128K reused 28,672 of the 131,072 prompt tokens from the prefix cache, so they are
not comparable with the zero-hit rows above: 37.1 s with MTP off and 39.2 s with MTP on. They are a lower bound on a cold run. Every other vLLM value in this table is a first run that reported 0 prefix-cache hits
(0 / 4,096, 0 / 16,384 and 0 / 32,768 prompt tokens, with MTP off and on; `summary.md` in each probes run directory).

The token-by-token numbers were measured before the 12-bit storage. By default `generate` now runs a prompt in chunks of up to 16,384 tokens
with the kernels in section 5. The bar for the project is a 16K cold prefill under 1.5 s; the compute floor is about 0.74 s (SHA-914).

**The 16K prompt in chunks** (SHA-1361; spark-5, checkpoint `6909a5be`, the page cache dropped before each process, nothing else on
the GPU or CPU; sparkforge-probes `runs/`, names after the date and ticket). Every row has the PLE table on disk (`--ple disk`,
the default without `--mtp` or `--drafter`) except the one marked resident (`--ple resident`, SHA-1458):

| prompt | sparkforge | to the first token | of it reading PLE rows from the SSD | runs |
|---|---|---|---|---|
| the harness's, one repeated passage: vLLM's 4.70 s | `13c9de0`, a layer's two mixers store their streams once (SHA-1621) | **2,516, 2,528, 2,529 and 2,530 ms** | 49 to 53 ms | 2027-01-02, SHA-1621, `ttft-change-1`, `-3`, `-4`, `-5` |
| the same | `28d236a`, `main` before it | 2,539, 2,550, 2,551 and 2,555 ms | 50 to 52 ms | 2027-01-02, SHA-1621, `ttft-main-1`, `-3`, `-4`, `-5` |
| the same | `28d236a`, `main` with SHA-1597 and SHA-1588 together | **2,566 and 2,563 ms** | 52 to 54 ms | 2027-01-02, SHA-914, `final-ttft-16k-t1`, `-t2` |
| the same | `e5de448`, the mixers' streams in tiles and their down weights in step order (SHA-1597) | **2,571, 2,582 and 2,578 ms** | 49 to 54 ms | 2027-01-01, SHA-1597, `ttft-change-1`, `-2`, `-3` |
| the same | `3c060e5`, `main` before it | 2,625, 2,620 and 2,635 ms | 51 to 54 ms | 2027-01-01, SHA-1597, `ttft-main-1`, `-2`, `-3` |
| the same | `4d939f6`, the grouped `gate_up` with two gate/up pairs a 512-thread block at BM 128 (SHA-1588), before SHA-1597 | 2,606, 2,605, **2,602** and 2,611 ms | 51 to 53 ms | 2027-01-01, SHA-1588, `ttft-change-1` to `-4` |
| the same | `d6eb91f`, `main` before it | 2,622, 2,627, 2,623 and **2,629** ms | 50 to 54 ms | 2027-01-01, SHA-1588, `ttft-main-1` to `-4` |
| the same | `c3390aa`, activation quantizers folded into the kernels before them (SHA-1457) | 2,629 ms | 52 ms | 2026-12-31, SHA-1457, `ttft-change-2` |
| the same | `7fc8566`, `main` before it | 2,730 and 2,729 ms | 51 and 50 ms | 2026-12-31, SHA-1457, `ttft-main-1`, `-3` |
| the same | `777fcc3`, one-pass mixer by default (SHA-1430) | 2,763 and 2,753 ms | 52 and 50 ms | 2026-12-30, SHA-1430, `ttft-one-2`, `-3` |
| the same | `777fcc3` with `--hc-exact` | 2,893 ms | 49 ms | 2026-12-30, SHA-1430, `ttft-exact-1` |
| the same | `86e892a`, shared expert in three MXFP8 kernels (SHA-1429) | 2,899 and 2,901 ms | 54 and 50 ms | 2026-12-29, SHA-1429, `ttft-folds-2`, `-3` |
| the same | `b68af51`, in six (SHA-1349) | 2,990, 2,995 and 3,010 ms | 42 to 53 ms | 2026-12-29, SHA-1429, `ttft-main-1`, `-2`, `-3` |
| the same | `f0842da`, before both | 3,027 and 3,029 ms | 43 and 48 ms | 2026-12-28, SHA-1361, `ckpt-16k-harness-1`, `-2` |
| prose, sparkforge's own docs (1,693 distinct tokens) | `7d9d957`, the PLE table resident, rows copied on the GPU (SHA-1458) | **2,605 and 2,685 ms** | none | 2026-12-31, SHA-1458, `prose-resident-2`, `-3` |
| the same | `7d9d957`, the table on disk | 2,811, 2,813 and 2,815 ms | 216 to 218 ms | 2026-12-31, SHA-1458, `prose-disk-1`, `-2`, `-3` |
| the same | `f0842da` | 3,209 to 3,216 ms | 216 to 222 ms | 2026-12-28, SHA-1361, `ckpt-16k-prose-4`, `-5`, `-6` |

vLLM's figure is one run, from another session. The SHA-1621 rows are four of five alternating pairs in one stop of the lane; the change was faster by 22 to 25 ms cold and 19 to 25 warm. Pair 2 is left out because its `main` run reads `cpu_shared: yes`; it agrees (2,553 against 2,522 ms). The harness prompt warm takes 2,475 to 2,489 ms at `13c9de0` against 2,494 to 2,510 at `28d236a`, 2,533 to 2,541 ms at `e5de448` against 2,572 to 2,591 at `3c060e5`, 2,559 to 2,569 at `4d939f6` against 2,573 to 2,589 at `d6eb91f`, and 2,584 ms at `c3390aa` against 2,687 and 2,694 at `7fc8566`. It took 2,720 and 2,716 ms at `777fcc3`, 2,856 with `--hc-exact` (means of 3); 2,048 tokens
took 624 ms at `f0842da`. The SHA-1588 rows come from four pairs in alternating order in one stop of the lane; the change was faster in each, by 16 to 22 ms cold and 4 to 24 warm. Only the bold two read `cpu_shared: no`: in the other six, other processes (the kernel's `rcu_preempt`, `node_exporter`, a short `python3`) used 1.3 to 2.1 cores in one or two 5-second readings, all 5 to 10 s into the checkpoint load and none during the timed prompt. The SHA-1458 rows come from three pairs of one binary in ABBA order, in one session. The resident table saved 128 to 208 ms
of the 216 to 218 ms read. The third resident run (`prose-resident-1`, 2,711 ms) had a CPU reading of 1.1 cores from other
processes, so it is not cited. Why the two cited resident runs differ by 80 ms is not known. Resident, the load copied
26.8 GiB more, took 24 to 31 s longer to copy and 5 s longer to read back, and left 14.9 to 15.7 GiB of `MemAvailable`
after the prompt chunk's memory, against 42.6 to 42.7 GiB on disk. Both modes' 64 output tokens matched across modes as
often as within one mode (`prose-disk-3` and `prose-resident-1` are identical; the others part at a near tie at token 2 or
8 to 9), and `verify` finds the device rows byte-identical to the host's (`verify-bench`). An earlier prose run at `3a4e7de` took 3,070 ms, but another program
used up to 2.0 CPU cores during it (`ckpt-16k-main-prose-1`). PR #223 emits the same prompt kernels, byte for byte.
The `777fcc3` rows come from three alternating pairs of one binary. The other run with the one pass (2,753 ms) and the other two with
`--hc-exact` (2,891 ms each) had one CPU reading of 1.0 to 1.2 cores from other processes, so they are not cited. The one pass was 129 to 141 ms
faster in every pair, as in SHA-1380's 10 pairs (median 136 ms).

The SHA-1457 rows come from three alternating pairs in one session. The other three runs (`ttft-change-1`, `-3` and `ttft-main-2`) had CPU readings of up to 1.6 cores from
other processes, so they are not cited; they read 2,628, 2,624 and 2,738 ms. The change was 102 to 109 ms faster in every pair.

A node-level trace of the prose prompt at `f0842da` (`ckpt-16k-prose-nsys`; one brief CPU reading above the limit, so read the shares, not the last digit):

| part of the chunk | ms | share |
|---|---|---|
| HyperConnection mixers (96) | 949 | 33% |
| routed experts' GEMMs (48 layers) | 826 | 28% |
| GDN with its projections (36 layers) | 529 | 18% |
| QSA with its projections (12 layers) | 332 | 11% |
| shared expert, router, routing, quantizing inputs, PLE, embedding, head | 273 | 9% |
| no kernel running | 0.1 | 0% |

- **Conclusion:** the 1.5 s target needs kernels about twice as fast. Better scheduling cannot help, because some kernel runs for
  all but 0.1 ms of the 2,909 ms in that trace.
- **What `--repeatable` costs** (SHA-1546, `0f44e72`, the harness prompt at 16,384 tokens, cold, the PLE table on disk, alternating pairs in one
  session): 3,271, 3,274 and 3,282 ms to the first token against 2,634 and 2,636, so 0.64 s, and decode stays at 30.7 to 30.8 tok/s against 30.6 and 30.9.
  The third default run (2,635 ms) had a CPU reading of 1.0 core from another process, so it is not cited. Asked twice, 30 of 30 questions gave
  the same tokens, against 16 of 30 by default, and `--mtp 4` gave the same 64 tokens twice.
- **Its answers are as good as the default's, as far as tested.** Two of those 30 ran to the 1,024-token limit with it and none by default, so 120 other
  long questions were asked in both modes, with the rule fixed first: 0 cut off in either, 91 right with it and 89 by default. One of the two
  also reached 858 and 1,008 tokens in two of five default runs. The other, a loop on one number, did not come back in five default runs and is unexplained;
  on its prompt every MoE layer matches decode's kernels with the same rounding (probes:SHA-1546-repeatable, runs `2026-12-31-SHA-1546-*`).
- **PLE rows stay on the SSD by default.** The read costs at most 0.22 s. `--ple resident` saves it (SHA-1458: 2,605 and 2,685 ms
  against 2,811 to 2,815 on disk) but takes 26.8 GiB more memory and about 25 s more load. On disk, a prompt of one chunk waits
  for the whole read before its first kernel, though only layer 1 needs the rows; overlapping them could hide only the
  embedding and layer 0 (`knowledge/playbooks/ple.md`).

**With speculation on, the first token comes 2.5–2.7% later** (SHA-1433). After the prompt's chunk, the MTP (draft) layer needs
its own four caches for every prompt position. It used to run in full, 8 positions at a time. It now stops at its last cache
write and takes 2,048 positions at a time. Measured on spark-5 at `2f4c448`, two runs a cell with
nothing else on the GPU or CPU, the page cache not dropped (probes `runs/2026-12-30-SHA-1433-final-*`, `SHA-1433-mtp-prefill/summary-final.txt`):

| prompt | plain | `--mtp 4` | added | of it the MTP prefill | `--mtp 4` before (`410a89b`, SHA-775): total, MTP prefill |
|---|---|---|---|---|---|
| 4K | 904.5 and 902.6 ms | 927.1 and 928.4 ms | 2.7% | 14.3 and 13.5 ms | 2,125.6, 1,120.0 ms |
| 16K | 2,731.1 and 2,729.0 ms | 2,794.1 and 2,802.2 ms | 2.5% | 54.1 and 53.7 ms | 7,527.7, 4,522.7 ms |

- **The two columns differ in one more way:** plain runs read their PLE rows from the SSD (24 ms at 4K, 42 and 49 ms at 16K), and `--mtp`
  keeps that table in GPU memory. Taking those reads off the plain times puts the added time at no more than about 5.5% at 4K
  and 4.2% at 16K (arithmetic).
- The totals before are from an older `main`, whose prompt chunk was slower too; only the MTP part is this change's.
- `2f4c448` is older than SHA-1457, which took about 0.1 s off a 16K prompt. The totals here have not been timed since, so compare them only with each other.
- **The drafts are as good.** On the checkpoint (`4782af0`), after a 4,096-token prompt, blocks and one position at a time gave the
  same 1,023 greedy tokens, with acceptance 0.961 / 0.905 / 0.861 / 0.701 against 0.965 / 0.905 / 0.866 / 0.693, both over
  231 rounds. Plain decode gives the same tokens. Cached values differ in their last bits: 1.8% of the keys and 1.3% of the
  values, each by at most one FP8 code beside a tolerance of 0.01 of the rms.
- **These rates compare the two prefills and say little about real answers.** The run ignores stop tokens, so most of the text comes
  after the answer has ended. In that run the first 24 tokens accepted 0.636 / 0.182 / 0.182 / 0.091 and the first 512
  0.928 / 0.816 / 0.752 / 0.592. The text also changes between runs, because prompt chunks are not bit-repeatable by default: a run at
  `9afa76f` read 0.531 / 0.071 / 0.009 / 0.005 in blocks and 0.532 / 0.074 / 0.010 / 0.005 by position. Its text was not kept, so the cause of
  that low reading is not confirmed. For acceptance on answers use the A/B prompts.
- **Caveat:** one earlier run of that check, at `a3f66e7`, had 2 of 2,110,976 values past the tolerance; the five runs since had none.

### Other engines (self-reported, not reproduced here)

- **DGPP** (open source, GB10 only): 43.5–51.9 tok/s with MTP depth 1; cold prefill 1.36 / 4.52 / 18.05 s
  at 2K / 8K / 32K.
- **Flux** (GB10): an opt-in 16K prefill at 8,712 tok/s (about 1.9 s), passing 16 of 18 exactness checks.
- **SGLang**: not in mainline for this model; a PR-branch build reports 41–42 tok/s on two Sparks.

Reproducing DGPP and SGLang on spark-5 with the same harness is the last item in SHA-914's work list.

### Speculative decoding with DFlash2 (SHA-884)

**Conclusion.** With 5 drafts a round from the DFlash2 checkpoint, sparkforge decodes the 8 fleet A/B prompts at 63.8 tok/s: 14% faster than its own MTP
at its best count, 2.1 times plain decode, and 5% faster than vLLM with the same drafter. The output equals plain decode's.

`generate --drafter` runs one block of the drafter, checks the first K tokens it drafts in one pass of K + 1 rows, and gives the drafter
the hidden states of the rows it kept. Everything here is greedy, 384 output tokens a prompt, on spark-5 (driver 580.178.04, CUDA 13.0.88) on
2026-12-31 at `ba47f7f`, the 6-draft row and the full-head run at `21ee622` (same kernels), with 4-bit draft heads. The draft counts were compared in one process a shape, where rounds and plain decode start from a copy of the same prompt state (test
`the_checkpoints_rounds_match_plain_decode_on_gb10`; probes `SHA-884-generate/logs` and `logs-2`).

| drafts, block rows | tok/s, mean of 8 prompts (range) | ms a round, pooled | tokens a round, pooled | acceptance by draft position |
|---|---|---|---|---|
| 3, 8 | 59.07 (43.8 to 71.4) | 50.0 | 2.83 | 0.796 / 0.596 / 0.442 |
| 4, 5 | 62.17 (42.5 to 79.6) | 53.3 | 3.07 | 0.769 / 0.568 / 0.409 / 0.325 |
| 4, 8 | 62.38 (42.9 to 80.3) | 53.6 | 3.11 | 0.783 / 0.579 / 0.417 / 0.329 |
| **5, 8 (the best fixed count)** | **63.78** (40.7 to 87.9) | 57.3 | 3.31 | 0.775 / 0.564 / 0.400 / 0.311 / 0.256 |
| 6, 8 | 63.36 (37.9 to 89.4) | 61.4 | 3.44 | 0.771 / 0.552 / 0.382 / 0.297 / 0.240 / 0.193 |
| 7, 8 | 61.74 (35.8 to 85.8) | 65.1 | 3.49 | 0.765 / 0.539 / 0.367 / 0.274 / 0.226 / 0.180 / 0.139 |
| vLLM + b12x, 7 drafts, two sessions | 60.55 and 60.91 | – | 3.62 and 3.60 | – |
| plain decode, same runs | 31.0 | – | – | – |

- **Direct observation:** every output equals plain decode's: 8 prompts at all six shapes, and at 5 and 7 drafts also code, arithmetic and prose
  prompts of 4,000 and 16,000 tokens.
- **Direct observation:** the best count depends on the text. Code and arithmetic do best with 5 to 7 drafts, the four prose and chat prompts with
  3. The best count for each prompt after the fact gives 66.6 tok/s, 4% more than 5 everywhere. Choosing it every round does better (next section).
- **Direct observation:** 8 block rows against 5, at 4 drafts, keep 1% more tokens a round and take 0.35 ms longer, so the speeds are level.
- **The drafter accepts what it does in vLLM.** At 7 drafts with the full `lm_head` for drafts, as vLLM has it, the 8 prompts take 869 rounds; vLLM's four passes
  over them took 826, 845, 867 and 876 (its text differs from pass to pass). By prompt, three are 1 to 4 rounds above vLLM's four and none is below, which four passes a prompt are too few to
  tell from chance. The check is `best.py acceptance` in probes `SHA-884-generate`.
- **The 4-bit draft head costs 1% of that and is still faster:** 878 rounds instead of 869, at 65.3 ms instead of 67.8, so 61.6 against 60.2 tok/s.
- **On the 8 short prompts** DFlash2 is faster than MTP on 6, and MTP on one prose and one chat prompt.
- **At long contexts** (table below) DFlash2 is far ahead on code and arithmetic and level on prose. Two `generate` runs of a long prompt do not give the same text (see the
  caveat at the end of this section), so a difference of a few tok/s there is not a finding.
- **Time to first token:** 2.8 s with DFlash2 and 7.0 to 7.2 s with MTP at 16,000 tokens, because the MTP layer has to run over the whole prompt and DFlash2 only takes its last 2,048
  positions. Both were timed when prompt chunks still read their PLE rows from the SSD. Since SHA-1458 they copy them on the GPU: DFlash2 then takes 2.51 to 2.52 s on the same prompts at `28d236a`.
- **Memory:** a run took at most 105.6 GiB of the machine's memory at 16,000 tokens and 102.6 on the short prompts, about 1 GiB more than MTP at short prompts.
- **Limits of the comparison with vLLM:** its rate is taken at an HTTP client and sparkforge's inside the process, which favors sparkforge by an amount not
  measured, and the two ran on different days.
- **What the runs' records say:** all read `gpu_shared: no`, and `cpu_shared: no` except the two marked in the next table.

`generate` with the prompt in chunks, 384 tokens, decode tok/s and first token (probes `runs/2026-12-31-SHA-884-gen-*`, the newest of each label). † `cpu_shared: yes`: system processes
used 1.0 to 1.1 cores in one 5 s reading of the run, in two attempts each.

| prompt | `--drafter`, 5 drafts | `--mtp 3` | plain decode |
|---|---|---|---|
| code, 4,000 tokens | 62.6, 0.96 s | 58.1 †, 2.01 s | 30.5 |
| arithmetic, 4,000 | 87.5 †, 0.95 s | 62.5, 1.98 s | 30.1 |
| prose, 4,000 | 42.0, 0.95 s | 43.0, 2.03 s | 30.5 |
| code, 16,000 | 60.7, 2.78 s | 51.6, 7.05 s | 30.3 |
| arithmetic, 16,000 | 86.6, 2.76 s | 61.0, 7.03 s | 31.3 |
| prose, 16,000 | 44.8, 2.81 s | 43.8, 7.20 s | 30.4 |

### Choosing the draft count every round (SHA-1545)

**Conclusion.** With `--drafts auto`, the default, the drafter's own confidence picks 2, 4, 6 or 7 drafts before each verify pass. That decodes 7.8% faster than a
fixed 5 on six short fleet prompts, both run with `generate`. On six prompts of 4,000 and 16,000 tokens it was 10.3% faster in a test that slows the fixed count
slightly. The output is the same.

The chance that a draft is accepted is estimated as sigmoid(-0.5 + 0.7 logit q), q being its share of the selector's score among 16 candidates. The host reads the 7
confidences after each round and replays the graph of the count with the best expected tokens for its time. Greedy, 384 tokens, spark-5, driver 580.178.04, CUDA
13.0.88, 2027-01-01, sparkforge `5227b5e`, 4-bit draft head, blocks of 8 rows. Every speed in this section is from a run that reads `gpu_shared: no` and `cpu_shared: no`.

| `generate --drafter --token-by-token` | `--drafts auto`, tok/s | `--drafts 5` | gain |
|---|---|---|---|
| code, two prompts | 89.41, 91.71 | 79.92, 88.01 | +11.9%, +4.2% |
| arithmetic, two prompts | 88.81, 83.29 | 82.29, 81.44 | +7.9%, +2.3% |
| prose, two prompts | 46.94, 46.53 | 42.00, 40.84 | +11.8%, +13.9% |
| **mean of the six** | **74.45** | 69.08 | **+7.8%** |

| six prompts of 4,000 and 16,000 tokens, one load, every count run as auto runs it | auto | 2 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|
| tok/s, mean | **69.69** | 52.95 | 62.62 | 63.19 | 64.05 | 63.55 |
| ms a round, mean | 57.40 | 47.81 | 55.75 | 59.63 | 63.95 | 67.89 |

- **Direct observation:** the rule is faster than 5 drafts on each of the twelve prompts, by 7.4 to 14.6% on the long ones.
- **The second table's fixed counts are not `generate --drafts K`.** They run through auto's graphs: the block drafts 7 tokens whatever the count, and the host reads
  every round's result. `generate --drafts 5` drafts 5 and replays rounds in batches, so its gap to auto should be a little smaller than 10.3%. Auto against it
  on long prompts has not been timed.
- **The two chat prompts are not in the first table.** System processes used a CPU core for one or more 5 s readings in at least one run of each pair, and two
  attempts at one prompt and one at the other left no clean pair. So these means are of six prompts and do not compare with the 63.8 above, which is of eight.
  Auto was made the default on those six (2027-01-01): a fixed 5 would have to be 32% faster than it read on both chat prompts for the gain over all eight to fall to 2%.
- **Direct observation:** every output equals plain decode's, at each of the five counts and with the rule, on the 8 short prompts and the 6 long ones, all started from one
  copied prompt state. `generate` gives the same ids with auto and with 5 on all 8. Two sampled runs (temperature 0.8) with one seed give the same ids.
- **Running rounds one by one costs 0.07 ms a round more than in batches** on the long prompts, at 7 drafts both ways. That covers the host's read after every round and one
  more drafted block a run. Inference: the block is about 0.06 ms of it (6.22 ms a block, 6 blocks, 621 rounds), so the read itself is too small to tell.
- **Limits:** the rule's two numbers and its table of round times were set on the 8 short prompts. The long prompts were not used to set them.

Sources: sparkforge-probes `SHA-1545-draft-scores` (README, `logs/rounds-long.log`, `logs/final-summary.txt`) and `runs/2027-01-01-SHA-1545-gen-*`.

### Speculative decoding with the MTP layer, on the 8 fleet A/B prompts (SHA-775, SHA-1484, SHA-1432, SHA-1493)

**Conclusion.** With 3 drafts a round, sparkforge's MTP is 8% faster than vLLM's native MTP k=4 on these prompts, and with the same 4 drafts
7%. Running the GDN recurrence once per verify pass (SHA-1493) took a 4-draft round from 61.0 to 57.9 ms.

`generate --mtp K` drafts K tokens with the checkpoint's MTP layer and checks them in one pass of K + 1 rows. All rows are greedy, 384
output tokens a prompt, sparkforge's prompt fed token by token unless the row says chunks. sparkforge ran on spark-5 (driver 580.178.04, CUDA
13.0.88): the first three rows from SHA-1493's two sessions, the newest run of each `SHA-1493-tbt*` label in sparkforge-probes' `runs/`; the next three at `f9eb3e1`, the first build with both the 4-bit draft head and SHA-1432's faster verify kernels, runs
`runs/2026-12-30-SHA-884-count-*`, the order of the draft counts rotating by prompt; the `55547ff` rows from
`runs/2026-12-30-SHA-1484-*`; plain decode at `aa5fe9b`, `runs/2026-12-29-SHA-775-fixed-*`. vLLM is from SHA-884's runs.

| | tok/s, mean of 8 prompts (range) | ms a round, pooled | acceptance by draft position | source |
|---|---|---|---|---|
| sparkforge `--mtp 3` at `e8149f9`, one recurrence launch a pass | **55.84** (43.0 to 68.4) | 51.4 | 0.777 / 0.574 / 0.414 | probes `SHA-1493-mtp-recurrence-once` |
| sparkforge `--mtp 4` at `e8149f9` | 55.26 (39.6 to 73.8) | 57.9 | 0.762 / 0.563 / 0.404 / 0.281 | same |
| the same at `f9eb3e1`, one launch a token, same sessions | 52.39 (37.6 to 69.6) | 61.0 | same ids, same rounds | same |
| `--mtp 3` at `f9eb3e1` | 53.27 (41.0 to 65.4) | 53.9 | 0.777 / 0.574 / 0.414 | probes `SHA-884-draft-count` |
| `--mtp 4` at `f9eb3e1` | 52.59 (37.7 to 70.3) | 60.8 | 0.762 / 0.563 / 0.404 / 0.281 | same |
| `--mtp 2` at `f9eb3e1` | 51.58 (43.1 to 59.9) | 46.7 | 0.783 / 0.584 | same |
| vLLM + b12x, DFlash2, 7 drafts | 60.55 | – | – | SHA-884 run 4 (`dflash7`) |
| vLLM + b12x, native MTP k=4 | 51.60 | – | 0.778 / 0.567 / 0.398 / 0.287 | SHA-884 run 1 (`mtp4-live`) |
| `--mtp 4` at `55547ff`, before SHA-1432's kernels | 49.52 (35.4 to 66.2) | 64.6 | 0.762 / 0.563 / 0.404 / 0.281 | probes `SHA-1484-mtp-draft-head` |
| the same, prompt in chunks (the default) | 48.48 (32.1 to 62.7) | – | 0.760 / 0.541 / 0.372 / 0.258 | same |
| `--mtp 4 --mtp-draft-head off` at `55547ff` | 42.59 (29.7 to 56.9) | 75.3 | 0.758 / 0.559 / 0.408 / 0.279 | same |
| sparkforge, no speculation | 31.32 | – | – | probes `SHA-775-mtp` lane stop 5 |

- **Direct observation (SHA-1493):** the 4-draft round is 2.98 to 3.46 ms shorter on every prompt, with the same ids and the same 3.010 tokens a round.
  The arena is 0.20 GiB instead of 0.71, because a GDN layer keeps one state and a log instead of a state per row.
- **Where the 3.1 ms come from (SHA-1493, two node traces a side on one prompt, shares only):** the recurrence went from 3.76 ms in 180 launches to
  1.87 in 36, `state_select` from 0.99 to 0.05, `gdn_out_proj`, which runs right after the recurrence, from 2.69 to 2.41, and nothing else moved by more than 0.10.
- **What those 16 runs' records say:** all read `gpu_shared: no` and `cpu_shared: no`. Five of the first session's runs read `cpu_shared: yes` and were
  run again in the second; the speeds of the repeats are within 0.3% of the first ones.
- **3 or 4 drafts (SHA-1493):** 3 is 1% ahead on average, which is one prompt's doing. 4 is best on prompts 0, 2 and 3, 3 on the other five; 2 was not timed on this
  build. At 3 drafts every prompt is 4.6 to 5.1% faster than at `f9eb3e1`. One of the eight 3-draft runs, prompt 5, reads `cpu_shared: yes`: 1.2 cores in one 5 s reading,
  92 s before the run ended, and its decode is the last 9 s. Without prompt 5 the two counts tie, 57.6 and 57.5 tok/s.
- **Direct observation:** the output ids equal plain decode's on all 8 prompts at 2, 3 and 4 drafts, and at 4 drafts with either draft
  head. Acceptance at 4 drafts is within 0.02 of vLLM's at every position.
- **Direct observation:** vLLM's native MTP k=4 averaged 51.60, 50.18 and 51.50 tok/s in three sessions (SHA-884 runs 1, 8 and 9). The
  table and the percentages use the best. With 3 drafts vLLM did 51.08.
- **Limit of the comparison:** vLLM streams over HTTP and its rate is taken at the client. sparkforge's is taken inside `generate`, which has no
  server. The difference is not measured and favors sparkforge, so it could account for part or all of the 7 to 8% lead.
- **Direct observation, at `f9eb3e1`:** no draft count is best on every prompt. The best is 4 on both math prompts and one of the two code prompts, 3 on
  the other code prompt, and 2 on the four prose and chat prompts. Picking the best for each prompt after the fact gives 55.1 tok/s.
- **Inference, from the same runs:** a round grows by about 7 ms per draft (46.7, 53.9 and 60.8 ms), so a draft pays only where it is accepted often enough. That is
  why text that accepts little does best with 2.
- **What the runs' records say, at `f9eb3e1`:** all 24 read `gpu_shared: no`. `cpu_shared` is `yes` in 7, from system daemons using 1.0 to 1.5
  cores in one 5 s reading (three in one run), each at least 26 s before the run ended. Decode is the last 6 to 10 s, so no such reading
  overlaps a decode time above.

The rest of this section is about the `55547ff` runs and the traces behind them.

- **Direct observation:** the 4-bit head takes 10.4 to 11.8 ms off a round on every prompt (pooled 75.3 to 64.6 ms) and tokens per
  round stay the same (3.004 and 3.010). It costs 0.33 GiB, and the load takes no longer (medians 57.9 and 57.4 s). In a traced round (nsys, 16
  rounds, shares only) the four draft reads of the head take 6.4 ms, against 16.3 in SHA-775's trace; the 5-row verify pass and accept
  are 72.5% of the round, the drafts' heads 10.0%, per-row verify kernels 9.4%, the rest of the drafts 6.3% and `state_select` 1.6%.
- **Direct observation:** averaged over the prompts, `--mtp 4`'s round took 64.7 ms at `55547ff`, 60.9 at `f9eb3e1` and takes 58.0 at `e8149f9`. vLLM's averages 62.0
  over the 16 requests of its run (tokens per round over tok/s).
- **What the runs' records say:** all 24 timed runs read `gpu_shared: no`. `cpu_shared` is `yes` in 7 of the 16 token-by-token runs and 3
  of the 8 chunked ones, for one 5 s reading (three in one run) of 1.0 to 1.7 cores used by system daemons, each at least 30 s before
  the run ended. Decode is the last 6 to 13 s, so no such reading overlaps a decode time above. On the three prompts where both token-by-token runs read `no`
  (1, 2 and 3) the saving is 10.4 to 10.5 ms a round.
- **Direct observation (SHA-1432, PR #235):** its faster 2-to-8-row kernels cut the 5-row verify pass inside a real round from 50.0 to 45.9 ms and
  the round from 73.2 to 68.7 ms, with the same output ids (medians of two traces a side on one prompt, `main` `dcf30e1` against `9e443b9`,
  probes `runs/2026-12-30-SHA-1432-round-*`). The traces read `cpu_shared: yes` from nsys itself, so they split a round's time and are not a
  speed to quote, and they used the full head for drafts.
- **Direct observation:** on the two prose prompts (2.3 tokens a round) `--mtp 4` decoded at 36.2 and 35.4 tok/s at `55547ff`, faster than plain
  decode (31.3). With the full head it was slower (29.8 and 29.7).
- **Caveat:** chunked prompts are not bit-repeatable without `--repeatable` (the MoE down adds rows with atomics), so chunked output can differ
  from plain decode's at near ties; the token-by-token rows are the exact ones.

## 2. How the decode step got from 57 ms to 32 ms

Batch-1 decode is limited by the bytes read per token, so its speed is set by bytes over bandwidth. "Bytes per token"
means the weights and state one decode step actually touches, not the checkpoint size: each of the 48 layers holds 512 routed
experts, but a token is routed to 10 of them, so only those 10 are read. The planner
(`plan-b5efc54.txt`, probes `SHA-916-decode-byte-budget`) counts 7,337.3 MB per token from these rows: routed experts 1,327.1 MB
(10 of 512 per layer: 884.7 MB gate/up plus 442.4 MB down), shared expert 243.3 MB, router 125.8 MB, GDN and QSA projections
2,794.1 MB, HyperConnection 1,283.2 MB, lm_head 1,271.4 MB, PLE projections 65.5 MB, GDN recurrent state 226.5 MB, and
0.4 MB of small tensors. These rows sum to 7,337.3 MB. The count is context-free: it excludes KV-cache reads, which the planner
adds separately (7.388 GB per token at its planning context). The measurements agree with the planned bytes to within 1% for
every GEMV (Nsight Compute, SHA-916).

| step | what changed | step time at 4K | decode tok/s | ticket |
|---|---|---|---|---|
| Runtime first working | step program, one CUDA graph per step, sampler, PLE | 57.2 ms (GPU span) | 17.4 | SHA-774 |
| QSA sparse attention rewritten | one CTA per query head walking positions one at a time (1,954 µs per launch) became 32 lane groups with 16-byte FP8 loads (42 µs per launch) | 34.2 ms (GPU span) | 28.8 | SHA-915 |
| PDL on the decode graph | each kernel starts streaming weights while its predecessor drains | 33.3 ms (GPU span; wall clock 34.03 → 33.47) | 29.9 | SHA-948 |
| 12-bit storage for `lm_head` and HyperConnection down | 6,861 MB read per token in place of 7,338, same output tokens | 31.5–31.8 ms (wall clock) | 31.5–31.8 | SHA-916 |
| vLLM, MTP off (for reference) | | 35.3 ms per token | 28.3 | SHA-914 |

**Where SHA-915's 23 ms came from (observation).** A node-level Nsight Systems trace of the 4096-token run
showed `qsa_sparse_attention` growing from 1.12 ms to 23.5 ms per step between position 64–128 and the
decode region, which was +22.40 ms of the +22.54 ms total growth; every other kernel changed by less
than 0.12 ms. The growth stops because the attended set stops growing: the indexer selects at most 512 groups of four positions
(2,048 positions), and the kernel also attends the trailing tokens of the last incomplete group, so the widest case is
2,051 positions (512 groups plus 3 trailing tokens; the `qsa_sparse_attention` check and benchmark use that 2,051 width). After the
rewrite the kernel costs 0.50 ms per step for 12 layers, and decode at 4K and 32K is within 3% of the
103-token rate.

**What PDL did and did not do (observation, with the explanation labelled as inference).** Output tokens
were identical with PDL on and off on the smoke prompt and the 4096 prompt (the 32,768 prompt was not
run). The gain is 0.56 ms per token untraced (wall clock, 29.38 → 29.88 tok/s) and 0.92 ms traced (mean step span). The
0.24–0.76 ms estimate was built from per-launch savings on one GEMV (0.5–1.6 µs × 474 launches), so it is closest to the
untraced figure: 0.56 ms falls inside it, while the traced 0.92 ms is 0.16 ms above its upper bound. Phase 1
alone (every kernel waits first) showed no clear gain. The per-kernel trace shows `gemv_hc_up` −1.33 ms and
`gemv_hc_down_inject` −0.53 ms, offset by `moe_mixed_down` +1.08 ms and `gdn_recurrence` +0.60 ms. Inference,
not measured: the early weight streams compete with the predecessor's last wave, so part of each
successor's gain shows up as a loss on the predecessor. The two tests that would settle it are in the
SHA-948 comment.

## 3. What is left: the byte budget

![Where the step is above the floor](step-budget.svg)

The floors, the chart and the per-kernel table below describe `b5efc54` (2026-12-01), before PDL and 12-bit storage. The table
has not been redone since.

**Floors.** The planner ceiling is 31.9 tok/s (31.3 ms). The 273 GB/s spec would allow 26.88 ms. A streaming-read
probe on spark-5 reached 262.6 GB/s at best, so the practical floor for 7,337 MB is about 27.9 ms (about 35.8 tok/s).
The step is 34.3 ms, which is 6.4 ms above the practical floor. Persistent grid-stride loops reach only
234–240 GB/s, but one-pass grids and 1024-thread CTAs over 16 KB chunks reach 255–263 GB/s, so the gap
looks like access shape, not hardware (SHA-916 comment; this is an inference that each kernel ticket tests).

**Per-kernel budget** (`runs/2026-12-01-SHA-915-nsys-node-4096`, decode region 4096–4351, sparkforge `b5efc54`;
bytes from the planner). Two different gaps appear on this page, so each is labelled: "over floor" in the table is a
kernel's time minus its bytes at the **273 GB/s spec**, counted for bandwidth kernels only (6.52 ms in total, against a
26.88 ms floor). The whole step, including latency-bound kernels and gaps, is 34.32 ms, which is 6.4 ms over the
**27.9 ms practical floor** at the measured 262.6 GB/s peak. The first gap is a per-kernel ranking; the second is the gap to a streaming-read
reference, and the two are not the same number. Neither is a savings estimate. The 27.9 ms floor uses the context-free
7,337 MB count, which leaves out KV-cache reads and counts GDN state traffic that can be served from L2, and the measured step
keeps 0.87 ms of latency-bound kernels and 0.06 ms of gaps even if every bandwidth kernel reached the floor. A recoverable-time estimate
would need the DRAM and cache bytes at the traced context, which this page does not have.

| kernel | launches/step | ms/step | GB/s in graph | % of 273 | ms over floor | ticket |
|---|---|---|---|---|---|---|
| `moe_mixed_gate_up` | 48 | 4.98 | 210 | 77% | 1.15 | SHA-804 |
| `gemv_gdn_in_proj` | 36 | 6.89 | 229 | 84% | 1.12 | **no ticket yet** |
| `gemv_hc_down_inject` | 96 | 3.24 | 198 | 72% | 0.89 | SHA-941 |
| `gemv_lm_head` | 1 | 5.34 | 238 | 87% | 0.69 | SHA-805, SHA-781 |
| `gemv_gdn_out_proj` | 36 | 2.81 | 208 | 76% | 0.67 | SHA-943 |
| `moe_mixed_down` | 48 | 2.55 | 206 | 75% | 0.63 | SHA-804 |
| `gemv_hc_up` | 97 | 2.84 | 224 | 82% | 0.51 | SHA-941 |
| `moe_router` | 48 | 0.82 | 154 | 56% | 0.36 | SHA-942 |
| `gemv_qsa_in_proj` | 12 | 1.92 | 230 | 84% | 0.30 | SHA-943 |
| `gemv_qsa_o_proj` | 12 | 0.92 | 211 | 77% | 0.21 | SHA-943 |
| `gdn_recurrence` | 36 | 0.75 | 303 (writes hit L2) | – | −0.08 | not a target |
| **bandwidth kernels, total** | | 33.39 | 220 | | **6.52** | |
| latency-bound kernels (QSA attention 0.51, index select 0.22, others) | 51 | 0.87 | – | – | – | |

**What Nsight Compute says about the large GEMVs (observation).** One launch each, cold L2, real shapes:
they run at 64–87% of 273 GB/s with 50–77% occupancy, the dominant stall is `long_scoreboard` (warps
waiting on memory), and six of them run only 1.1–2.5 waves per SM, so the last wave leaves SMs idle.
Those six kernels make up 337 of the step's 525 launches. `moe_router` launches 64 CTAs (0.22 waves) at
23% occupancy. The hypothesis that one-row-per-CTA shapes recover the bandwidth held for
`gemv_hc_down_inject` in isolation (211 → 247 GB/s), but there the fused combine and norm cost more than the
shape did, so the design that tested best is a separate pre-pass plus a one-row GEMV launched with PDL
(31.84 → 28.15 µs, SHA-941). Built against the later one-row kernel (PR #90) with PDL on, it gained 0.4–0.5 µs per
launch in isolation, but 10 randomized 4K step pairs detected no gain (median paired difference at least −0.229 and
at most +0.192 ms, one-sided 98.9% sign-test bounds), so it was not adopted (2026-12-07).

**Levers still open, by ms at stake** (the first four overlap, so the numbers do not add):
wave tails and PDL on the 337 short launches (4.05 ms over floor together), MoE gate/up and down (1.8 ms), HyperConnection
GEMVs (1.4 ms), router (0.36 ms), then fewer bytes: FP8 or lossless 12-bit storage for the BF16 tensors
(`lm_head` is 1.27 GB of BF16; SHA-916, SHA-781), and speculative decoding (SHA-775).

### Lossless 12-bit storage for `lm_head` (`--bf16-storage bf12`; the default, `auto`, since 2026-12-22)

**Conclusion.** Storing `lm_head` in a lossless 12-bit form takes the 4K decode step from 33.4–33.6 ms to
32.0–32.1 ms with the same output tokens, measured on spark-5 on 2026-12-20.

- **What it is (source: `src/bf12.rs`, `src/codegen.rs` `GEMV_BF12`).** With the option, the loader packs each BF16
  weight of `lm_head` into a sign-and-mantissa byte and a 4-bit exponent code against a per-row base; a weight outside
  its row's window of 15 exponents is an escape, held exactly in a side table. The GEMV rebuilds each weight's BF16
  bits in registers and sums in the BF16 GEMV's lane ownership and order.
- **Bytes (planner).** `lm_head` reads 955.5 MB per token in place of 1,271.4 MB; the context-free step is 7,022 MB
  in place of 7,338 MB.
- **Kernel (measured, `verify --bench --bf16-storage bf12`, sparkforge `227c106`, lane up and idle, two runs).**
  12-bit GEMV 3,901.9 and 3,891.4 µs (245 and 246 GB/s on 955.5 MB); BF16 GEMV of the same launch shape in the same
  runs 5,146.7 and 5,142.2 µs (247 GB/s on 1,271.4 MB). All 248,320 outputs have the BF16 GEMV's bits, on random
  weights with 38,577 escapes and one row at the limit of 64. The kernel uses 80 registers a thread against 54
  (`nvcc -Xptxas -v` on the emitted kernel), which leaves room for 3 CTAs per SM by the register budget (inferred;
  not read from Nsight Compute).
- **Step (measured, six randomized pairs of full-model `generate` runs at a 4,096-token prompt, 256 steps, one lane
  stop, one build run with and without the option).** Without: 33.367–33.557 ms. With: 32.000–32.113 ms. Every pair
  favours the option by 1.367–1.495 ms (mean 1.432 ms; exact randomization p = 1/64, `paired.py judge` verdict GAIN).
  All 12 runs printed the same 256 output ids. Without the option this build emits the same source, plan and
  manifest as main `38ea9c2`.
- **Mechanism.** The step is bound by bytes read; the head's launch reads 316 MB fewer, and the saving in the step
  (1.43 ms) is a little more than the saving in the isolated kernel (1.25 ms).
- **Limits.** One model, one checkpoint (`6909a5be`), one session. A matrix with more than 64 escapes in a row, or
  more than one per 512 weights overall, fails the load by name; this checkpoint's `lm_head` has at most 5 in a row.
  Load time: the read-back took 11.7–11.9 s against 11.0–11.2 s in the six runs of each kind. The step is still above
  the 32 ms target of SHA-916 by up to 0.1 ms; packing the HyperConnection down linears as well brings it below
  (next section). The HyperConnection up, router and PLE matrices (about 831 MB of BF16 per token) are not packed yet;
  they fit the format on this checkpoint (sparkforge-probes `SHA-916-decode-byte-budget/README.md` §4) but run in
  other kernels, untimed with 12-bit rows.
- **To falsify:** `SHA-916-decode-byte-budget/bf12-step/run-series.sh` with a new drawn order; a pair in which the
  run with the option is not faster, or any run whose output ids differ, contradicts the above.

Runs: sparkforge-probes `runs/2026-12-19-SHA-916-bf12-verify-flash-next-227c106-{1,2}` and
`runs/2026-12-20-SHA-916-bf12-{b,c}{1..6}-4096`, order `SHA-916-decode-byte-budget/bf12-step/order-bf12.json`.

### Lossless 12-bit storage for the HyperConnection down linears (same option)

Both sections were measured with `--bf16-storage bf12`, against runs without it. Since 2026-12-22 the default is
`auto`, which plans Flash Next exactly as `bf12` does (`lm_head`, `hc_down_inject` and `hc_down_final` packed; only
the storage name in the plan notes differs, `tests/bf12_storage.rs`); `--bf16-storage checkpoint` gives the old
default. Measured on the default itself (spark-5, 2026-12-22/23, sparkforge `bde21be`, six randomized pairs of 4K
`generate` in one build): 31.47–31.78 ms with no option against 33.37–33.59 ms with `--bf16-storage checkpoint`, every
pair faster by 1.79–1.99 ms (mean 1.86 ms, p = 1/64, GAIN), the same 256 output ids in every run; read-back 11.8–12.6 s
against 10.9–11.6 s. One checkpoint run failed to load (CUDA out of memory) and its pair was rerun whole (sparkforge-probes
`SHA-916-decode-byte-budget/bf12-default/README.md`).

**Conclusion.** With `--bf16-storage bf12`, packing the HyperConnection down linears as well as `lm_head` takes the 4K
decode step from 32.00–32.13 ms to 31.44–31.67 ms with the same output tokens, below SHA-916's 32 ms target, measured
on spark-5 on 2026-12-21.

- **What it is (source: `src/codegen.rs` `HC_DOWN_BF12`, `src/bf12.rs` `Layout::ByThread`).** The down kernel's
  weights (`hc_down_inject`: 320 down rows plus 4 injection rows, 10,240 wide; `hc_down_final`: 320 rows) are packed
  in the same 12-bit format, laid out by thread: each of the CTA's 320 threads reads its 32 sign-and-mantissa bytes as
  two 16-byte loads and its 16 exponent bytes as one, before the PDL wait, as the BF16 kernel reads its rows. Each
  weight's BF16 bits are rebuilt in registers and summed in the BF16 kernel's order. A mixer of other than 4 streams
  fails planning by name.
- **Bytes (planner).** The down linears read 482.9 MB per token in place of 643.6 MB; with `lm_head` the context-free
  step is 6,861 MB in place of 7,022 MB (7,338 MB without the option).
- **Kernel (measured, `verify --bench --bf16-storage bf12`, sparkforge `3632696`, lane up and idle at the start;
  every BF16 time is from the same run, in the same mode).** Outputs, `state_out` and `normalized` are bitwise those of
  the BF16 down kernel on every input; a wrong row base, a wrong escape and a zeroed stream-boundary escape are each
  caught. The check's weights put 64 escapes in one row of each matrix, so their times are not the checkpoint's (at
  most 29 in a row); the escape-free column reads zeroed packed rows, rotated over at least three L2s of the bytes
  read.

  | row | 12-bit, checked weights | 12-bit, escape-free | BF16 |
  |---|---|---|---|
  | `gemv_hc_down_inject` | 31.0 µs (1.066) | 23.2 µs (0.798) | 29.1 µs |
  | `gemv_hc_down_inject pdl` | 27.3 µs (1.028) | 20.2 µs (0.758), 246 GB/s | 26.6 µs |
  | `gemv_hc_down_final` | 26.0 µs (0.906) | 23.3 µs (0.811) | 28.7 µs |
  | `gemv_hc_down_final pdl` | 20.6 µs (0.797) | 20.4 µs (0.791) | 25.8 µs |
  | `hc_mixer` (down then up) | — | 51.6 µs (0.852) | 60.5 µs |
  | `hc_mixer pdl` | — | 44.8 µs (0.872) | 51.4 µs |

  The BF16 mixer read 56.6–56.7 µs plain and 49.3–49.4 µs chained in two earlier runs (`bc01356`, `6bbc4ce`), so the
  mixer ratio is 0.85–0.91 across runs (cause of the spread unverified; the lane was checked idle only at the start).
  An earlier escape-free run at `6bbc4ce` rotated only 8 copies of 4.98 MB, below three L2s, and read up to 265 GB/s,
  above the floor: superseded. 62 registers a thread against 69 (`nvcc -Xptxas -v`), which leaves room for 3 CTAs of
  320 threads per SM instead of 2 by the register budget (inferred).
- **Step (measured, six randomized pairs of full-model `generate` runs at a 4,096-token prompt, 256 steps, one lane
  stop; base main `01f7f93`, change `8ebe170`, both with the option).** Base 32.000–32.134 ms, change 31.437–31.666
  ms. Every pair favours the change by 0.467–0.563 ms (mean 0.499 ms; exact randomization p = 1/64, verdict GAIN).
  All 12 runs printed the same 256 output ids.
- **Mechanism (measured in part).** On escape-free rows the 12-bit down kernel takes 0.76–0.81 of the BF16
  kernel's time for 0.75 of its bytes, so it stays close to bound by bytes read, saving about 6 µs a launch. With the
  check's weights it is slower because one row holds 64 escapes and each CTA owns one row: the slowest row sets the
  kernel's time (inferred from the two columns; not profiled). The whole mixer saves 5–9 µs, and 96 mixers × about
  5 µs is the 0.50 ms the step gained. A timing-only kernel that skipped one stream's loads had gained 0.243 ms
  (probes `SHA-916-decode-byte-budget/hc-bytes`). An earlier reading of `bc01356`'s rows, that the down kernel alone
  was slower and the gain was only in the pair, compared escape-heavy and escape-free weights and is withdrawn.
- **Limits.** One model, one checkpoint (`6909a5be`), one session. Load: weights copied in 30.9–33.4 s and read back
  in 12.1–12.7 s, against 30.5–30.9 s and 11.8–12.0 s for main with the option.
- **To falsify:** `SHA-916-decode-byte-budget/bf12-hcdown/run-series.sh` with a new drawn order; a pair in which the
  change is not faster, or any run whose output ids differ, contradicts the above.

Runs: sparkforge-probes `runs/2026-12-21-SHA-916-bf12-hcdown-verify-flash-next-3632696` (earlier: `-6bbc4ce`, `-bc01356`, `-8ebe170-idle`) and
`runs/2026-12-21-SHA-916-hcdown-{b,c}{1..6}-4096`, order `SHA-916-decode-byte-budget/bf12-hcdown/order-hcdown.json`.

## 4. Dense models, for reference

These runs check the runtime and the kernel families on models with an easy reference. There is no vLLM
measurement of them on record, so this section makes no comparison.

**Llama 3.1 8B, BF16, end to end** (PR #26, spark-5, CUDA 13.0, 2026-11-26; one CUDA graph per step; the first 24
steps match the CPU reference with a worst logit error of 1.37e-2 against a tolerance of 1/64):

| context | measured | planner ceiling |
|---|---|---|
| 1K | 15.5 tok/s | 15.5 |
| 4K | 15.0 | 15.1 |
| 32K | 12.1 | 12.2 |

The BF16 GEMVs already run at about 90% of the 273 GB/s spec (`lm_head` 235–251 GB/s across days), so a
dense BF16 model has no GEMV headroom left. Its remaining gains are fewer bytes (NVFP4 or W4A16) and fewer launches.

**Qwen3-30B-A3B decode estimate at 32K** (sum of verified kernel times, not an end-to-end run): BF16 24.4 tok/s
against a planner ceiling of 25.3; NVFP4 39.4 tok/s against 43.5.

## 5. What is merged and what is not

As of `94bab85` (2026-12-30), `main` has the Flash Next decode runtime, a kernel for every stage of a 16K prompt, and a runner
that chains them, which `generate` calls. The times at 16K in this table are kernels timed alone in `verify --bench` and added up
over the layers that use them; section 1 has the measured prompt.

| work | ticket | state | where |
|---|---|---|---|
| Flash Next step runtime (graph per step, arenas, sampler, PLE) | SHA-774 | merged | PR #68 (`675dad5`) |
| QSA sparse attention rewrite (23.5 → 0.50 ms per step) | SHA-915 | merged | PR #82 (`71ae378`) |
| PDL across the decode graph (−0.56 ms per token) | SHA-948 | merged | PR #89 (`a91d498`) |
| Waiting kernels read step data with ordinary loads, a correctness fix: 31.76 → 31.81 ms per token over 6 pairs at 4K, within noise; a slowdown of up to about 1% is not ruled out | SHA-1466 | merged with this change | sparkforge-probes `SHA-1466-pdl-step-inputs` |
| HyperConnection down, one row per CTA | SHA-941 | merged; no gain in the step | PR #90 (`1338fe6`) |
| `moe_mixed_down` prefetch under PDL; faster `moe_router` top-k | SHA-995, SHA-942 | merged | PRs #126, #147 |
| Lossless 12-bit storage, on by default (step below the 32 ms target) | SHA-916 | merged | PRs #151, #153, #157 |
| Decode GEMVs for 2 to 8 rows, for speculative decoding | SHA-979, SHA-1336 | merged; the MTP verify pass runs them | PRs #160, #205 |
| MTP speculative decoding (`generate --mtp K`): 42.7 tok/s on the 8 A/B prompts | SHA-775 | merged | sparkforge-probes `SHA-775-mtp` |
| MTP drafts scored with the 4-bit `lm_head` copy: 42.6 → 49.5 tok/s on the same prompts | SHA-1484 | merged; with SHA-1432's kernels 52.6 at 4 drafts and 53.3 at 3, with SHA-1493 55.3 and 55.8 | PR #241, sparkforge-probes `SHA-884-draft-count` |
| Prompt with `--mtp`: the draft layer's caches only, in blocks (4,523 → 54 ms at 16K) | SHA-1433 | merged with this change | sparkforge-probes `SHA-1433-mtp-prefill` |
| The 2-to-8-row kernels made faster, and one launch for the recurrence: a chained pass without attention 48.5 → 42.5 ms at 5 tokens, 65.9 → 54.0 at 8 | SHA-1432 | merged; the verify pass runs all of them | PR #235, [`gemv-m2-5.md`](../knowledge/playbooks/gemv-m2-5.md) |
| The one-launch recurrence in `generate --mtp`: 52.4 → 55.3 tok/s at 4 drafts and 53.3 → 55.8 at 3 on the 8 fleet prompts, a 4-draft round 61.0 → 57.9 ms, same ids | SHA-1493 | merged | sparkforge-probes `SHA-1493-mtp-recurrence-once` |
| DFlash2 speculative decoding (`generate --drafter`): 63.8 tok/s at 5 drafts on the 8 fleet prompts, against 55.8 with MTP, same ids | SHA-884 | merged with this change; the drafter's kernels in PR #230 | sparkforge-probes `SHA-884-generate`, [`dflash2-drafter.md`](../knowledge/playbooks/dflash2-drafter.md) |
| Draft count chosen every round (`--drafts auto`, the default): 74.5 against 69.1 tok/s at a fixed 5 on six of the fleet prompts, 69.7 against 63.2 on six long ones with the 5 run through auto's graphs, same ids | SHA-1545 | merged with this change | sparkforge-probes `SHA-1545-draft-scores`, [`dflash2-drafter.md`](../knowledge/playbooks/dflash2-drafter.md) |
| QSA decode attention on tensor cores, and the MTP verify pass's 5 rows in one launch: 32.6 µs added per launch in the 4K graph against 43.5 (0.39 against 0.54 ms per step, decode tok/s unchanged beyond spread); verify-pass attention 43.1 against 178.1 µs per layer, about 1.6 ms per round at 4K | SHA-1315 | merged with this change | sparkforge-probes `SHA-1315-qsa-decode-tc`, [`qsa-attention.md`](../knowledge/playbooks/qsa-attention.md) |
| `gemv_gdn_in_proj` in 960-thread, 15 KB blocks (close to the bandwidth probe's best, 1,024 threads and 16 KB) | SHA-974 | tried, not built: 7 µs a launch faster alone, 0.13 ms a step slower | [`gemv-m1.md`](../knowledge/playbooks/gemv-m1.md), "Tried" |
| MoE gate/up and down | SHA-804 | tried, kernels unchanged: no version made the layer or the step faster | [`moe-grouped-gemv.md`](../knowledge/playbooks/moe-grouped-gemv.md), "Tried" |
| MXFP8 waves | SHA-943 | open | |
| Prompt: MoE layer, 945 ms at 16K (routed experts 800, shared expert with the quantizer for both 91) | SHA-759, SHA-777, SHA-1323, SHA-1349, SHA-1429, SHA-1455, SHA-1457 | merged | PRs #155, #163, #170, #214; shared expert in three kernels, SHA-1429; `down` with stationary activations, SHA-1455 |
| Prompt: MXFP8 projections, 163–179 TFLOP/s at 16K (`shared_down` 112) | SHA-776, SHA-1352 | merged | PRs #173, #178 |
| Prompt: HyperConnection mixers, 0.60 s at 16K in one pass with the streams in tiles and stored once per layer (exact kernels 0.80–0.85) | SHA-1360, SHA-1380, SHA-1430, SHA-1597, SHA-1621 | merged; one pass the default after a full accuracy benchmark | PRs #194, #217, #220; SHA-1430; SHA-1597; SHA-1621 |
| Prompt: embedding and PLE, about 22 ms at 16K | SHA-1364 | merged | PR #191 |
| Prompt: activation quantizers folded into the kernels before them, about 100 ms less at 16K | SHA-1457 | merged with this change | [`prefill-gemm.md`](../knowledge/playbooks/prefill-gemm.md), sparkforge-probes `SHA-1457-quantizer-folds` |
| Prompt: QSA sparse attention, 187 ms at 16K | SHA-757 | merged | PR #200 (`14d9722`) |
| Prompt: Gated DeltaNet, 126–129 ms at 16K | SHA-778 | merged | PR #204 (`ddcbba7`) |
| Prompt: chunk runner, 2.53 s to the first token at 16K | SHA-1361, SHA-1430 | merged, runs in `generate`; checked layer by layer on the checkpoint | PRs #203 (`4751c9e`), #208 (`6a6e832`), #215 (`f0842da`); checks: #219 (`d15b600`), #222 (`1b7307a`) |
| Correctness gate and logprob harness against the fleet stack | SHA-773 | `sparkforge gate` merged; ticket still open | PR #133 |
| Flash Next decode against Hugging Face's own model code (step pipe, float32 reference) | SHA-1225 | merged; `sparkforge gate` PASS on both prompt sets: top-1 agreement 94.4% / 95.0% (Hugging Face's own BF16 run: 94.3% / 94.9%), error after layer 48 0.138 / 0.124 against a limit of 0.198. Decode only, up to position 2,560 | PRs #239, #243; run of `660cca7`: sparkforge-probes `SHA-1225-flash-next-golden/engine-2` |

SHA-774's items against its own done-when: the 28 tok/s gate is met at 4K, 32K and 128K (30.5 tok/s at 128K, section 1). Still open is
teacher-forced logprob agreement with the fleet engine. In the one greedy comparison on record, sparkforge and vLLM
agreed on the first 12 output tokens of the 103-token smoke prompt and then diverged. Decode's correctness is judged against Hugging Face's
model code instead (SHA-1225, above), because the fleet engine decodes with other activation formats.

## 6. Prefill (dense models)

Numbers for Llama 3.1 8B shapes on spark-5 (`verify --bench`), which is the dense path that exists today:

| kernel | result | reference |
|---|---|---|
| BF16 GEMMs, M = 2048 | 65.6–75.1 TFLOP/s | cuBLAS (PyTorch 2.13) 81.3–100.8 TFLOP/s |
| `attn_prefill` (FlashAttention-2 style), 2048 / 8192 tokens | 68.4–68.9 / 79.6–80.3 TFLOP/s | a 192 × 64 tile reaches 85.3 at 8192 |
| Llama 3.1 8B prompt, end to end (`generate`) | 4,176 tok/s at 2,048 tokens (490 ms to first token); 3,859 tok/s at 8,192 | |

The BF16 GEMMs are at 70–92% of cuBLAS depending on the shape; `gemm_down_proj` (K = 14,336) is the weakest at 70%.
Flash Next's prefill targets, set in SHA-914: every kernel at least 60% of the measured `mma.sync` peak for its
format (249 TFLOPS for FP8 m16n8k32, 498 TFLOPS for FP4 m16n8k64), and 16K prompts prefilled in 16K chunks so the
experts are read a quarter as often as with 4K chunks.

## 7. How to reproduce a number

- **Kernel rows:** `cargo run --release --features cuda -- verify <config> --bench` on a GB10. Every PR that cites a number
  records the host, CUDA version and the run.
- **Saved runs:** `tools/save-run.sh <ticket> <label> -- verify <config> --bench` in `sparkforge-probes` stores the command,
  output, commit, environment and a source hash for each side under `runs/`. `PROFILE=nsys` or `PROFILE=ncu` keeps the report.
- **Decode against vLLM:** `SHA-774-flash-next-runtime/` in `sparkforge-probes` holds the shared prompt builder, the vLLM harness
  (`vllm-baseline/vllm_baseline.py`), the MTP-off launcher and the context sweep (`context-sweep/run-sweep.sh`).
- **Budget:** `SHA-916-decode-byte-budget/byte_budget.py` joins `sparkforge plan` output with a node-level trace.
- **Speculative decode (SHA-775):** `generate <checkpoint> --tokens <ids> --steps 256 --mtp 4 --json spec.json`, and the
  same with `--mtp-index-share off`. The report holds tok/s, rounds, mean tokens emitted per round and the acceptance
  at each draft position; README's Flash Next notes list every field. The resident PLE table it needs takes about
  105 GB, so it runs with the vLLM lane stopped. With DFlash2, `--drafter <dir>` in place of `--mtp 4`.
- **Speculative decode against plain decode (SHA-884):** `SHA-884-generate/run-lane-series.sh` in `sparkforge-probes`, or by hand
  `cargo test --release --features cuda --test block_round the_checkpoints_rounds_match_plain_decode_on_gb10 -- --ignored --nocapture`
  with the variables its comment names; it fails if one is missing.

**Things that make rows incomparable.** Session bandwidth varies by a few percent (the Llama `lm_head` read 235–251 GB/s on
different days). The MoE layer bench moved to DRAM-rotated weight sets in PR #45 and the QSA select bench to L2-evicted keys
in PR #53, so rows before and after those PRs differ. SHA-1319 made that eviction read instead of write: select times at 2,051
and 32K tokens from before it are about 2% and 3% high. SHA-1341 made every rotated row evict L2 before its warm-ups: isolated
times of short rows from before it are up to about 13% low, and rows of more than about 40 MB move by 4% or less
(`knowledge/bench-timing.md` has each row's error and new time). SHA-804 made the MoE layer bench rotate over at least 16 expert
sets: Flash Next's isolated and PDL-chained MoE layer times from before it are about 12% and 15% low. The vLLM engine shares the GPU and some runs were discarded when it was
busy. Full-model runs stop the vLLM lane on spark-5 and need approval each time.

Per-kernel history, with the PR behind each number, is in [kernels.md](kernels.md).
