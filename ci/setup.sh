#!/usr/bin/env bash
# setup.sh <name> <commit>: check out <commit> to trees/<name> and make envs/<name>, the released wheels (0.3.9) with that
# commit's Python files over them. Nothing is compiled.
set -euo pipefail
name=$1; commit=$2
git worktree add -q --detach "trees/$name" "$commit"
uv venv -q --python 3.12 "envs/$name"
export VIRTUAL_ENV="$PWD/envs/$name"
uv pip install -q --torch-backend cpu leann-core==0.3.9 leann-backend-hnsw==0.3.9 leann-backend-ivf \
  leann-backend-diskann==0.3.9 pytest pytest-timeout pytest-asyncio hypothesis fastapi httpx
"envs/$name/bin/python" - "trees/$name" <<'PY'
import importlib.util, pathlib, shutil, sys
tree = pathlib.Path(sys.argv[1]) / "packages"
for name, src in (("leann", "leann-core/src/leann"), ("leann_backend_hnsw", "leann-backend-hnsw/leann_backend_hnsw"),
                  ("leann_backend_ivf", "leann-backend-ivf/leann_backend_ivf"),
                  ("leann_backend_diskann", "leann-backend-diskann/leann_backend_diskann")):
    dst = pathlib.Path(importlib.util.find_spec(name).origin).parent
    files = [f for f in (tree / src).rglob("*.py") if not (f.name == "__init__.py" and "backend" in name)]
    for f in files:
        target = dst / f.relative_to(tree / src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, target)
    print(name, len(files), "files ->", dst)
PY
