#!/usr/bin/env bash
# Generated Code Factory verification entry point.
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

# Specs and open changes, with OpenSpec's warnings as failures. The version is pinned here because the
# shared CI workflow installs 1.6.0, which passes requirements that 2.1.1 reports as too long. Keep it
# equal to PINNED in tools/openspec-refresh.sh.
v=2.1.1
if [ "$(openspec --version 2>/dev/null)" = "$v" ]; then openspec=(openspec)
else openspec=(npx --yes "@fission-ai/openspec@$v"); fi
"${openspec[@]}" validate --all --strict --no-interactive

cargo test --locked
cargo check --locked --features cuda
git diff --check
