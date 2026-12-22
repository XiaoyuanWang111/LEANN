"""Time of a filtered search on an index with stored vectors: 100,000 passages of about 1 KB, a new filter each time."""
import logging, sys, tempfile, time
from pathlib import Path
import numpy as np
logging.disable(logging.CRITICAL)
from leann.api import LeannBuilder, LeannSearcher
backend, n, dim = sys.argv[1], int(sys.argv[2]), 32
rng = np.random.default_rng(0)
centers = rng.normal(size=(n // 200, dim)); c = rng.integers(len(centers), size=n)
v = (centers[c] + 0.7 * rng.normal(size=(n, dim))).astype(np.float32); v /= np.linalg.norm(v, axis=1, keepdims=True)
rank = rng.permutation(n); filler = "lorem ipsum dolor sit amet " * 35
path = str(Path(tempfile.mkdtemp()) / "x.leann")
b = LeannBuilder(backend, embedding_model="fake", dimensions=dim, is_recompute=False, **({"is_compact": False} if backend == "hnsw" else {}))
for i in range(n): b.add_text(f"p{i} {filler}", metadata={"r": int(rank[i])})
t = time.time(); b.build_index_from_arrays(path, [str(i) for i in range(n)], v)
print(f"# {backend} N={n} built in {time.time()-t:.0f}s", flush=True)
s = LeannSearcher(path, recompute_embeddings=False, enable_warmup=False); cur = {}
s.backend_impl.compute_query_embedding = lambda *a, **k: cur["q"]
print("share that matches | results | recall@5 | median ms, new filter each time | worst ms")
for share in (1.0, 0.5, 0.2, 0.1, 0.05, 0.01, 0.001):
    took, got, rec = [], 0, 0.0
    for turn in range(10):
        limit = int(n * share) - turn if share < 1 else n + turn  # a different filter every time
        q = (v[rng.integers(n)] + 0.04 * rng.normal(size=dim)).astype(np.float32); cur["q"] = q[None]
        t = time.time(); res = s.search("q", top_k=5, metadata_filters={"r": {"<": limit}}); took.append(1000 * (time.time() - t))
        ids = np.flatnonzero(rank < limit); want = {str(j) for j in ids[np.argsort(-(v[ids] @ q))[:5]]}
        got += len(res); rec += len(want & {r.id for r in res}) / len(want)
    print(f"{share:.1%} | {got/10:.1f} | {rec/10:.2f} | {np.median(took):.1f} | {max(took):.1f}", flush=True)
s.cleanup()
