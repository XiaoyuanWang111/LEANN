"""Filtered search with a real model: LEANN's own sources, all-MiniLM-L6-v2, against an exact scan of the matching chunks.

real_model.py <tree> <backend>. The index recomputes embeddings where the backend can (the default)."""
import logging, os, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
logging.disable(logging.CRITICAL)
from leann.api import LeannBuilder, LeannSearcher
from leann.embedding_compute import compute_embeddings
tree, backend = Path(sys.argv[1]), sys.argv[2]
MODEL, K = "sentence-transformers/all-MiniLM-L6-v2", 5
chunks = []
for name in subprocess.run(["git", "-C", str(tree), "ls-files", "*.py", "*.md"], capture_output=True, text=True).stdout.split("\n"):
    if name and (tree / name).is_file():
        text = (tree / name).read_text(encoding="utf-8", errors="replace")
        chunks += [(text[i : i + 800], {"file": name, "kind": Path(name).suffix, "top": name.split("/")[0]}) for i in range(0, len(text), 800) if text[i : i + 800].strip()]
texts = [t for t, _ in chunks]; meta = [m for _, m in chunks]; n = len(texts)
t = time.time(); vectors = compute_embeddings(texts, MODEL, is_build=True).astype(np.float32)
print(f"# {backend}: {n} chunks embedded in {time.time()-t:.0f}s", flush=True)
path = str(Path(tempfile.mkdtemp()) / "docs.leann")
builder = LeannBuilder(backend, embedding_model=MODEL, dimensions=vectors.shape[1], distance_metric="mips")
for text, m in chunks: builder.add_text(text, metadata=m)
builder.build_index_from_arrays(path, [str(i) for i in range(n)], vectors)
questions = ["How does the embedding server start?", "How are passages stored on disk?", "Which distance metrics are supported?",
             "How do I add documents to an existing index?", "How is the graph pruned?", "What happens when a file is deleted?",
             "How do I use Ollama for chat?", "How are code files split into chunks?"]
Q = compute_embeddings(questions, MODEL, is_query=True).astype(np.float32)
small = sorted({m["file"] for m in meta}, key=lambda f: (abs(sum(m["file"] == f for m in meta) - 8), f))[0]
filters = [("one small file", {"file": {"==": small}}), ("docs", {"top": {"==": "docs"}}), ("tests", {"top": {"==": "tests"}}),
           ("markdown", {"kind": {"==": ".md"}}), ("python", {"kind": {"==": ".py"}}), ("no match", {"kind": {"==": ".rs"}})]
searcher = LeannSearcher(path, enable_warmup=True)
searcher.search("warm up", top_k=K)
print("filter | matching | mean results | recall@5 | seconds per query, first | median")
for name, f in [("none", None), *filters]:
    keep = np.array([f is None or all(m[k] == v["=="] for k, v in f.items()) for m in meta]); ids = np.flatnonzero(keep)
    got = rec = 0; took = []
    for q, question in zip(Q, questions):
        t = time.time(); res = searcher.search(question, top_k=K, metadata_filters=f); took.append(time.time() - t)
        want = {str(j) for j in ids[np.argsort(-(vectors[ids] @ q))[:K]]}
        got += len(res); rec += len(want & {r.id for r in res}) / max(1, len(want))
        assert all(keep[int(r.id)] for r in res)
    print(f"{name} | {len(ids)} | {got/len(questions):.2f} | {rec/len(questions) if len(ids) else float('nan'):.2f} | {took[0]:.2f} | {np.median(took):.2f}", flush=True)
searcher.cleanup()
