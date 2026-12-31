# sparkforge — repo instructions

This repo uses **OpenSpec** for spec-driven development, layered with the global PAI
framework (`~/.claude/CLAUDE.md`) by **scope**. Read this before multi-step work here.

## Ask before any work on a Spark

**Don't do any work on a Spark (spark-1 to spark-5) until Shawn has said yes to that Spark in this conversation.**

- **Work** is anything that uses its memory, CPU, GPU or disk, or changes something there. That includes `nvcc` and `cargo` builds,
  `nsys export` and `nsys stats`, Python scripts, and copying files to it. "CPU only" is still work: CPU and GPU share one memory
  pool, and a loaded model can leave less than 4 GB free. Looking (`free`, `ps`, `nvidia-smi`, logs) is fine.
- **spark-5 is this repo's only test machine.** Ask once per ticket and conversation, and say what you'll run. That yes covers the
  ticket's builds, runs and trace exports there, and `spark-reap.sh` at the end. Stopping the vLLM lane still needs its own yes each time.
- **spark-1 to spark-4 are not spare build machines.** They serve production models, and spark-3 and spark-4 run one model
  together. If spark-5 is busy, wait for your turn or ask. Don't move the job to another Spark.
- **These are not a yes:** an idle GPU, a ticket, a script or README that names the host, an earlier session, or approval for a
  different Spark.

On 2026-12-30 a session on this repo compiled with `nvcc` on spark-4, using only the CPU. That killed the model running across
spark-3 and spark-4 for three hours.

## This repo

- **Target:** NVIDIA DGX Spark only (GB10, cc 12.1, `sm_121a`). `openspec/config.yaml` lists the
  hardware limits and conventions every change must respect; the capability specs are in
  `openspec/specs/`.
- **Delivery:** Code Factory (automatic `codex-review`, advisory). Work from a Linear issue in team
  SHA, project "sparkforge": `wt switch --create <issue branch>`, `wt step commit`, `wt ready`.
  Merge on GitHub only.
- **"Done" for a kernel** means `cargo run --release --features cuda -- verify <config> --bench`
  passes on a GB10, with the host, CUDA version and numbers recorded in the PR. CI runs only
  `openspec validate --all --strict`, `cargo test` and `cargo check --features cuda` (it has no GPU).
- **Before sizing a kernel ticket or choosing a kernel design**, run the `gb10-kernel-planning`
  skill (`.agents/skills/gb10-kernel-planning/`). It reads the GB10 knowledge pack (`knowledge/`),
  labels every claim the plan rests on as measured, published, code or unverified, names a decision
  experiment for each unverified one, looks up newer sm_120/sm_121 work, and writes the findings back
  to the kernel's playbook.

## Keeping local docs & capstone report current

When a PR merges a kernel change, changes a headline decode/prefill number, or adds a new GB10
hardware measurement, update the affected local documentation before closing the ticket (either in
the same PR or an immediate doc follow-up):

- **`README.md` ("Where it stands")** and **`docs/performance.md` (§1 headline tables & §5 merge status)**:
  keep decode/prefill tables, byte budget, and merged vs. open status in sync with `main`.
- **`docs/kernels.md`**: record new or changed per-kernel numbers with commit/PR and host provenance.
- **`knowledge/gb10.md` and `knowledge/playbooks/*.md`**: record new hardware measurements or
  kernel-class lessons with explicit provenance labels (`measured`, `published`, `code`, `unverified`).
  Run `cargo test --test knowledge` after editing `knowledge/`.
- **Capstone report & interactive visualizer (`~/Developer/Kernel-Engg/capstone/`):** when milestone
  numbers change (e.g., E2E 16K prefill `SHA-1361`/`SHA-757`/`SHA-778`, MTP `SHA-775`, context
  sweeps, or new hardware ceilings) or an open empirical tracker item changes, even with no new
  number or kernel merge, follow `~/Developer/Kernel-Engg/capstone/AGENTS.md` to update
  `scripts/generate_figures.py`, regenerate PDF/SVG figures, update the LaTeX sections and tracker,
  and refresh `https://pages.swesty.net/kernels/qwen3.8-flash-next/`.

## Experiment inputs and GB10 runs (sparkforge-probes)

- **Where they live:** a separate private repo, `sparkforge-probes`: Gitea
  `gitea.swesty.net/swesty/sparkforge-probes` (primary) and `github.com/swesty/sparkforge-probes`
  (mirror), cloned at `~/Developer/experiments/sparkforge-probes` on m5. Each ticket gets a
  `SHA-<n>-<slug>/` directory, and each experiment has a README naming the command, the host and
  the PR.
- **Scripts:** `save-run.sh`, `spark-sync.sh`, `spark-reap.sh` and `spark-gpu.sh` are in that repo's `tools/`
  directory, not in sparkforge: `tools/spark-reap.sh` alone does not exist here. Run them as
  `~/Developer/experiments/sparkforge-probes/tools/<name>` from inside a sparkforge checkout; the
  `tools/<name>` forms below mean that path.
- **Inputs:** a hand-written script, standalone `.cu` prototype, patch or small data file that runs
  on spark-5 or produces a number for a PR goes there from the start, not in a session scratchpad
  (files under `/private/tmp` disappear after about 3 days). Commit and push it before the PR cites
  it. Don't keep outputs that can be rebuilt: `target/`, cubins, `emit/` directories, nsys `.sqlite`
  exports.
- **Runs:** save a run whenever a number goes into a PR or a profile informs a design choice, using
  `tools/save-run.sh <ticket> <label> -- verify <config> --bench` from a sparkforge checkout
  (`PROFILE=nsys` or `PROFILE=ncu` keeps the report, in Git LFS). It records the command, output,
  commit, environment and a source hash for each side under `runs/`. If the hashes differ, the
  spark-5 build was not this tree. Cite the run directory in the PR, and add the headline numbers to
  `runs/progression.md` after the merge.
- **Take a turn on spark-5's GPU:** sessions share it, and a benchmark that overlaps other GPU work can read
  more than twice its real time. `save-run.sh` and `spark-sync.sh --build` queue by themselves. Start anything
  else that uses the GPU or builds there through `tools/spark-gpu.sh`: `timing SHA-<n> -- <cmd>` for
  benchmarks and profiles (alone), `shared SHA-<n> -- <cmd>` for correctness checks and builds, and
  `here timing SHA-<n> -- <script>` for a series run from m5 or a vLLM lane stop (still ask before every
  stop). `status` shows who holds the GPU and who waits. Don't write another idle check. The sparkforge-probes
  README has the details.
- **Cite a timing only from a run whose `env.txt` says `gpu_shared: no` and `cpu_shared: no`.** CPU work such as a build
  slows the prefill GEMMs, and CPU programs that read a lot of memory slow every memory-bound kernel, decode included.
  vLLM takes no turns, so a run can still be disturbed; rerun it if either line says `yes` or `unknown`.
- **spark-5 directories:** each ticket builds and runs in its own `~/experiments/sparkforge-sha<n>`,
  created and refreshed only by `tools/spark-sync.sh <ticket>` from sparkforge-probes. The script
  mirrors the checkout (rsync `--delete`, so nothing hand-written survives there) and writes a
  `.sparkforge-owner` marker naming the ticket, branch and commit. Point `save-run.sh` at it with
  `REMOTE_DIR=~/experiments/sparkforge-sha<n>`. A ticket's second directory (a paired run's base,
  a variant) is `SUFFIX=<s> tools/spark-sync.sh <ticket>`, `~/experiments/sparkforge-sha<n>-<s>`,
  with `<s>` lowercase letters and digits. Hand-written inputs never live only on spark-5; they go
  in sparkforge-probes first.
- **Deleting a ticket's directory (automatic):** after the PR merges and the issue is Done, the
  session that owns the ticket runs `tools/spark-reap.sh <ticket> --pr <n>` without asking
  (`--dry-run` shows what it would move). `SUFFIX=<s>` reaps the ticket's `-<s>` directory. A
  marked directory is reaped this way, never moved by hand, because a hand move skips every check
  below. The script moves the directory to `~/experiments/.trash/<UTC date>-<name>` only if all of
  these hold, and otherwise changes nothing:
  - the marker names that ticket;
  - the PR is merged, and the marker's commit is its merge commit or one of its commits;
  - every file except rebuildable output (`target/`, `__pycache__/`, `emit/`, `*.sqlite`) is
    byte-identical to that commit;
  - every `.nsys-rep` / `.ncu-rep` matches an LFS object in sparkforge-probes `origin/main` after
    a fetch;
  - no process has its working directory or an open file under it.
  Put the script's manifest line in the completion note. `spark-reap.sh --purge` deletes trash
  entries dated more than 7 days ago, by the name's prefix (`20261218-<name>` or
  `2026-12-18-<name>`); a name with no date is listed as kept, and `--purge --dry-run` lists what
  it would delete and removes nothing.
- **If `spark-reap.sh` refuses:** copy any unique file to sparkforge-probes and push it, then ask
  for an explicit go-ahead naming the directory, as for any other directory.
- **Every other directory** under spark-5 `~/experiments` (no marker, or another ticket's: the
  shared `sparkforge`, baselines, FlashInfer, other sessions') is deleted only after checking that
  every hand-written file and every `.nsys-rep` / `.ncu-rep` in it has a checksum-matched copy in
  sparkforge-probes as pushed to Gitea (`origin/main` after a fetch), and after an explicit
  go-ahead naming the directories. Only skip a report if the user approved discarding it.
- **Sweep:** `spark-reap.sh --list` shows every marked directory with its ticket and age. When a
  ticket has been Done or Canceled for 7 days and its session is gone, reap it the same way.
- **Local worktrees** are removed by the owning session with `wt remove <its branch>` after
  checking the worktree is clean and at the PR head. Never `wt step prune`: it removes other
  sessions' merged worktrees too.

## Source of truth

- **OpenSpec owns the durable spec.** `openspec/specs/` is the source of truth for what
  each capability currently does. `openspec/changes/` holds in-flight proposals.
- **PAI owns execution + verification.** The PAI Algorithm (PRD + ISC in `MEMORY/WORK/`)
  drives *how* work gets done and verified.

## The loop (OpenSpec stage → PAI Algorithm phase)

| OpenSpec | PAI Algorithm |
|---|---|
| `/openspec-propose` (proposal + tasks + spec deltas) | OBSERVE — its `tasks.md` **seeds the ISC** |
| `/openspec-apply-change` | BUILD + EXECUTE |
| PAI VERIFY | ISC pass/fail in `PRD.md` |
| `openspec archive <change>` + git | LEARN — the CLI merges deltas into `openspec/specs/` |

## Rules

- **PRD references OpenSpec; it never duplicates it.** A PAI `PRD.md` for work here puts the
  change name + `openspec/changes/<name>/` path in its Context and derives ISC from
  `tasks.md`. Do not restate the spec in the PRD.
- **Bringing an OpenSpec change into a PAI run:** use the `_OPENSPEC` PAI skill
  (`~/.claude/skills/_OPENSPEC/`) to seed a PRD from a change.
- **Spec edits go through OpenSpec** (`/openspec-propose` → `/openspec-apply-change` → `openspec archive <change>`),
  not by hand-editing `openspec/specs/` — except for backfilling already-built capabilities.
- OpenSpec skills (`openspec-propose`, `-apply-change`, `-explore`, `-update-change`) live in
  `.agents/skills/`; `.claude/skills/` holds relative links to them. `skillsScope: project` in
  `openspec/config.yaml` keeps them in the repo. There are no `/opsx:*` commands in 2.x; invoke the
  skills (for example `/openspec-propose`) or just ask.
- **Merge specs and archive with the CLI: `openspec archive <change>`.** It applies deltas in code
  (an identical ADDED requirement is a no-op, a conflicting one aborts). The agent-driven
  `openspec-sync-specs` and `openspec-archive-change` skills are deliberately not installed here:
  codex-review found their 2.1.1 instructions can write outside the specs root through a symlink,
  leave a multi-capability sync half-applied, race the archive move, and overwrite a re-synced
  ADDED requirement (upstream Fission-AI/OpenSpec#2289).
- **Refresh the skills only with `tools/openspec-refresh.sh`**, never a bare `openspec update`. It
  refuses to run unless `openspec --version` is the pinned 2.1.1, then runs `openspec update` on
  the repo that contains the script, removes the two skills above (only their generated
  `SKILL.md`, even when the update fails), and checks that each `.claude/skills` link resolves to
  its own `.agents/skills` directory. Never run `openspec update --force` here: it also deletes the
  global `~/.codex/prompts/opsx-*` files other repos use. After changing the script, run
  `tools/test-openspec-refresh.sh` (stub `openspec`, no GPU or network needed).
