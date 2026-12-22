"""How many nodes a walk of a given complexity visits, and the recall of 'pool' walks for filtered search."""
import logging, sys, tempfile, time, math
from pathlib import Path
import numpy as np
logging.disable(logging.CRITICAL)
from leann.api import LeannBuilder, LeannSearcher
import leann_backend_hnsw.hnsw_backend
dim, Q = 64, 40
rng = np.random.default_rng(0)
for n in [int(x) for x in sys.argv[1:]]:
    nc = max(8, n // 100)
    centers = rng.normal(size=(nc, dim)); c = rng.integers(nc, size=n)
    v = (centers[c] + 0.7 * rng.normal(size=(n, dim))).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    d = Path(tempfile.mkdtemp()); t = time.time()
    b = LeannBuilder("hnsw", embedding_model="fake", dimensions=dim, is_recompute=False, is_compact=False)
    for i in range(n): b.add_text(f"p{i}")
    b.build_index_from_arrays(str(d / "x.leann"), list(range(n)), v)
    s = LeannSearcher(str(d / "x.leann"), recompute_embeddings=False, enable_warmup=False)
    print(f"# N={n} built in {time.time()-t:.0f}s", flush=True)
    qs = [(v[i] + 0.3 * rng.normal(size=dim).astype(np.float32) / 8)[None].astype(np.float32) for i in rng.choice(n, Q, replace=False)]
    truth = [np.argsort(-(v @ q[0])) for q in qs]
    memo = {}
    def walk(qi, ef):
        if (qi, ef) not in memo:
            r = s.backend_impl.search(qs[qi], n, complexity=ef, recompute_embeddings=False)
            memo[qi, ef] = np.array([int(x) for x in r["labels"][0] if x != "-1"])
        return memo[qi, ef]
    print("ef | visited mean | visited/ef | recall@5 | recall@20 | recall@ef")
    for ef in (32, 64, 128, 256, 512, 1024, 2048):
        if ef > n: break
        vis = [walk(i, ef) for i in range(Q)]
        rec = lambda k: np.mean([len(set(w[:k]) & set(truth[i][:k])) / k for i, w in enumerate(vis)])
        m = np.mean([len(w) for w in vis])
        print(f"{ef} | {m:.0f} | {m/ef:.1f} | {rec(5):.3f} | {rec(20):.3f} | {rec(ef):.3f}", flush=True)
    print("filter | matches | top_k | complexity | a | first pool | rounds | visited | visited/last pool | recall | results")
    perm = rng.permutation(n); cperm = rng.permutation(nc)
    for kind in ("random", "clustered"):
        for frac in (0.5, 0.2, 0.05, 0.01):
            if kind == "random": mask = np.zeros(n, bool); mask[perm[: int(n * frac)]] = True
            else: mask = np.isin(c, cperm[: max(1, round(nc * frac))])
            m = int(mask.sum())
            want = [t[mask[t]] for t in truth]
            for k in (5, 20):
                for cx in (32, 64):
                    for a in (1, 2, 4, 8):
                        pool0 = min(n, max(cx, math.ceil(a * k * n / m)))
                        R = V = VP = REC = G = 0
                        for i in range(Q):
                            pool = pool0; r = 1
                            while True:
                                w = walk(i, pool); got = w[:pool][mask[w[:pool]]][:k]
                                if len(got) >= min(k, m) or pool >= n: break
                                pool = min(n, 2 * pool); r += 1
                            R += r; V += len(w); VP += len(w) / pool; G += len(got)
                            REC += len(set(got) & set(want[i][:k])) / min(k, m)
                        print(f"{kind} {frac:.0%} | {m} | {k} | {cx} | {a} | {pool0} | {R/Q:.2f} | {V/Q:.0f} | {VP/Q:.1f} | {REC/Q:.3f} | {G/Q:.1f}", flush=True)
                        if len(memo) > 3000: memo.clear()
    s.cleanup()
