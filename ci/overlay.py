"""overlay.py copy|check <name>: put the Python files of trees/<name> over the wheels in envs/<name>, or check that they
are still there. Every file is written as a new one, so an environment never shares a file with another or with uv's cache."""
import hashlib, importlib.util, pathlib, shutil, sys
mode, name = sys.argv[1:]
tree = pathlib.Path("trees") / name / "packages"
digest, bad = hashlib.sha256(), []
for module, src in (("leann", "leann-core/src/leann"), ("leann_backend_hnsw", "leann-backend-hnsw/leann_backend_hnsw"),
                    ("leann_backend_ivf", "leann-backend-ivf/leann_backend_ivf"),
                    ("leann_backend_diskann", "leann-backend-diskann/leann_backend_diskann")):
    dst = pathlib.Path(importlib.util.find_spec(module).origin).parent
    assert f"envs/{name}/" in dst.as_posix(), dst
    for f in sorted((tree / src).rglob("*.py")):
        if f.name == "__init__.py" and "backend" in module: continue
        target = dst / f.relative_to(tree / src)
        if mode == "copy":
            target.parent.mkdir(parents=True, exist_ok=True); target.unlink(missing_ok=True); shutil.copy(f, target)
        if not target.is_file() or target.read_bytes() != f.read_bytes() or target.stat().st_nlink != 1: bad.append(str(target))
        digest.update(f.read_bytes())
print(f"overlay {mode} {name}: python files {digest.hexdigest()[:12]}, {len(bad)} wrong")
if bad: sys.exit("\n".join(bad))
