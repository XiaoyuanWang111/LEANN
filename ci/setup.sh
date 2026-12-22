#!/usr/bin/env bash
# setup.sh <name> <commit>: check out <commit> to trees/<name> and make envs/<name>, the released wheels (0.3.9) with that
# commit's Python files over them. Nothing is compiled.
set -euo pipefail
name=$1; commit=$2
git worktree add -q --detach "trees/$name" "$commit"
uv venv -q --python 3.12 "envs/$name"
export VIRTUAL_ENV="$PWD/envs/$name"
uv pip install -q --link-mode copy --torch-backend cpu leann-core==0.3.9 leann-backend-hnsw==0.3.9 leann-backend-ivf \
  leann-backend-diskann==0.3.9 pytest pytest-timeout pytest-asyncio hypothesis fastapi httpx
"envs/$name/bin/python" ci/overlay.py copy "$name"
