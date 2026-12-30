# sparkforge — Agent Instructions

Read [`CLAUDE.md`](CLAUDE.md) before starting work in this repository; it is the canonical agent
instructions file for OpenSpec, `sparkforge-probes`, GB10 GPU locking (`spark-gpu.sh`), and PR
delivery.

## Ask before any work on a Spark

**Don't do any work on a Spark (spark-1 to spark-5) until Shawn has said yes to that Spark in this conversation.** Compiling,
trace exports, Python and copying files there all count, even if they use only the CPU: CPU and GPU share one memory pool, and an
`nvcc` run on spark-4 killed a production model on 2026-12-30. Looking (`free`, `ps`, `nvidia-smi`, logs) is fine. spark-5 is this
repo's only test machine; never use spark-1 to spark-4 as spare build machines. Details: `CLAUDE.md`, same heading.

## Local Docs & Capstone Sync Rule

Keep local documentation current as work lands rather than letting headline tables drift behind `main`:

1. Update `README.md` ("Where it stands"), `docs/performance.md` (§1 and §5), `docs/kernels.md`,
   and `knowledge/` (`gb10.md` / playbooks) whenever a PR merges a kernel change, changes a
   headline decode/prefill result, or adds a new GB10 hardware measurement (verify with
   `cargo test --test knowledge`).
2. Cite a `spark-5` timing only from a run whose `env.txt` records `gpu_shared: no` and `cpu_shared: no`.
3. When milestone numbers or open empirical tracker items change, also update the LaTeX capstone
   report, figures, and live visualizer per `~/Developer/Kernel-Engg/capstone/AGENTS.md`.
