"""Filtered search on LEANN main: results returned and recall against an exact scan of the matching passages.
Stored vectors (is_recompute=False) so no model or server is needed; the traversal is the same."""
import logging, sys, tempfile, time
from pathlib import Path
import numpy as np
logging.disable(logging.CRITICAL)
from leann.api import LeannBuilder, LeannSearcher
import leann_backend_hnsw.hnsw_backend
dim, K, Q = 64, 5, 20
rng = np.random.default_rng(0)
print("N | filter | matching | mode | mean results of 5 | recall@5 | queries with too few | ms/query")
for n in [int(x) for x in sys.argv[1:]]:
    nc = max(8, n // 100)
    centers = rng.normal(size=(nc, dim)); c = rng.integers(nc, size=n)
    v = (centers[c] + 0.7 * rng.normal(size=(n, dim))).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    order = rng.permutation(n); rank = np.empty(n, int); rank[order] = np.arange(n)
    d = Path(tempfile.mkdtemp())
    b = LeannBuilder("hnsw", embedding_model="fake", dimensions=dim, is_recompute=False, is_compact=False)
    for i in range(n): b.add_text(f"p{i}", metadata={"r": int(rank[i]), "file": f"f{c[i]}"})
    b.build_index_from_arrays(str(d / "x.leann"), list(range(n)), v)
    s = LeannSearcher(str(d / "x.leann"), recompute_embeddings=False, enable_warmup=False)
    qs = rng.choice(n, Q, replace=False); cur = {}
    s.backend_impl.compute_query_embedding = lambda *a, **k: cur["q"]
    real = s.backend_impl.search
    def widened(q, k, complexity=64, **kw): return real(q, k, complexity=max(complexity, k), **kw)
    filters = [("random 1%", {"r": {"<": n // 100}}, np.flatnonzero(rank < n // 100)),
               ("random 0.1%", {"r": {"<": max(5, n // 1000)}}, np.flatnonzero(rank < max(5, n // 1000))),
               ("one file", {"file": {"==": "f3"}}, np.flatnonzero(c == 3))]
    for name, f, ids in filters:
        for mode, fn in (("main", real), ("efSearch=k", widened)):
            s.backend_impl.search = fn; got = rec = few = 0; t = time.time()
            for qi in qs:
                q = v[qi] + 0.3 * rng.normal(size=dim).astype(np.float32) / 8; cur["q"] = q[None].astype(np.float32)
                res = s.search("q", top_k=K, metadata_filters=f)
                want = {str(j) for j in ids[np.argsort(-(v[ids] @ q))[:K]]}
                got += len(res); rec += len(want & {r.id for r in res}) / len(want); few += len(res) < len(want)
            print(f"{n} | {name} | {len(ids)} | {mode} | {got/Q:.2f} | {rec/Q:.2f} | {few}/{Q} | {(time.time()-t)*1000/Q:.0f}", flush=True)
    s.cleanup()
