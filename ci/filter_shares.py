"""Results, recall and passages embedded by share of matching passages: default (recompute) HNSW index, stub server."""
import logging, subprocess, sys, tempfile, time
from pathlib import Path
import msgpack, numpy as np, zmq
from leann.api import LeannBuilder, LeannSearcher
import leann_backend_hnsw.hnsw_backend
logging.disable(logging.CRITICAL)
port, dim, Q = 5913, 64, 8
rng = np.random.default_rng(0)
def ask(msg):
    s = zmq.Context.instance().socket(zmq.REQ); s.setsockopt(zmq.RCVTIMEO, 20000); s.connect(f"tcp://127.0.0.1:{port}")
    s.send(msgpack.packb(msg)); r = msgpack.unpackb(s.recv()); s.close(); return r
n, k = int(sys.argv[1]), int(sys.argv[2])
nc = max(8, n // 100)
centers = rng.normal(size=(nc, dim)); c = rng.integers(nc, size=n)
v = (centers[c] + 0.7 * rng.normal(size=(n, dim))).astype(np.float32)
v /= np.linalg.norm(v, axis=1, keepdims=True)
rank = rng.permutation(n)
d = Path(tempfile.mkdtemp()); np.save(d / "v.npy", v)
b = LeannBuilder("hnsw", embedding_model="fake", dimensions=dim, is_recompute=True, is_compact=True)
for i in range(n): b.add_text(f"passage {i}", metadata={"r": int(rank[i]), "c": int(c[i])})
b.build_index_from_arrays(str(d / "x.leann"), list(range(n)), v)
srv = subprocess.Popen([sys.executable, str(Path(__file__).with_name("fake_server.py")), str(d / "v.npy"), str(port)])
try:
    ask(["__STATS__"])
    s = LeannSearcher(str(d / "x.leann"), enable_warmup=False); cur = {}
    s.backend_impl._ensure_server_running = lambda *a, **kw: port
    s.backend_impl.compute_query_embedding = lambda *a, **kw: cur["q"]
    qs = [(v[i] + 0.3 * rng.normal(size=dim) / 8)[None].astype(np.float32) for i in rng.choice(n, Q, replace=False)]
    print(f"N={n} top_k={k} complexity=64 | matches | results | recall | distinct passages embedded | seconds")
    rows = [("no filter", None, np.ones(n, bool))]
    rows += [(f"random {f:g}%", {"r": {"<": int(n * f / 100)}}, rank < n * f // 100) for f in (90, 50, 20, 10, 5, 1)]
    rows += [(f"clusters {f}%", {"c": {"<": nc * f // 100}}, c < nc * f // 100) for f in (50, 20, 10)]
    rows += [("one file", {"c": {"==": 3}}, c == 3), ("none", {"r": {"<": 0}}, rank < 0)]
    for name, f, mask in rows:
        got = rec = emb = 0; m = int(mask.sum()); ids = np.flatnonzero(mask); t = time.time()
        for q in qs:
            cur["q"] = q; res = s.search("q", top_k=k, metadata_filters=f)
            want = {str(j) for j in ids[np.argsort(-(v[ids] @ q[0]))[:k]]}
            got += len(res); rec += len(want & {r.id for r in res}) / max(1, len(want)); emb += ask(["__STATS__"])[0]
        print(f"{name} | {m} | {got/Q:.1f} | {rec/Q if m else float('nan'):.2f} | {emb/Q:.0f} | {(time.time()-t)/Q:.2f}", flush=True)
    s.cleanup(); del s
finally:
    try: ask(["__QUIT__"])
    except Exception: srv.kill()
    srv.wait(10)
