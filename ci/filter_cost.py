"""How many passages a filtered search recomputes on a default (recompute) HNSW index of LEANN main."""
import logging, subprocess, sys, tempfile, time
from pathlib import Path
import msgpack, numpy as np, zmq
from leann.api import LeannBuilder, LeannSearcher
import leann_backend_hnsw.hnsw_backend  # registers "hnsw"

logging.disable(logging.CRITICAL)
port, dim = 5911, 64
rng = np.random.default_rng(0)
def ask(msg):
    s = zmq.Context.instance().socket(zmq.REQ); s.setsockopt(zmq.RCVTIMEO, 20000); s.connect(f"tcp://127.0.0.1:{port}")
    s.send(msgpack.packb(msg)); r = msgpack.unpackb(s.recv()); s.close(); return r
print("N, matching passages, results, backend searches, distinct passages embedded, share of index, passages requested, seconds")
for n in [int(x) for x in sys.argv[1:]]:
    centers = rng.normal(size=(max(8, n // 100), dim))
    v = (centers[rng.integers(len(centers), size=n)] + 0.7 * rng.normal(size=(n, dim))).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    d = Path(tempfile.mkdtemp()); np.save(d / "v.npy", v)
    order = rng.permutation(n)
    tag = {int(order[i]): ("five" if i < 5 else "fifty" if i < 55 else "tenth" if i < 55 + n // 10 else "rest") for i in range(n)}
    b = LeannBuilder("hnsw", embedding_model="fake", dimensions=dim, is_recompute=True, is_compact=False)
    for i in range(n): b.add_text(f"passage {i}", metadata={"file_name": tag[i]})
    b.build_index_from_arrays(str(d / "x.leann"), list(range(n)), v)
    srv = subprocess.Popen([sys.executable, str(Path(__file__).with_name("fake_server.py")), str(d / "v.npy"), str(port)])
    try:
        ask(["__STATS__"])
        s = LeannSearcher(str(d / "x.leann"), enable_warmup=False)
        q = v[int(order[-1])][None] + 0.02
        s.backend_impl._ensure_server_running = lambda *a, **k: port
        s.backend_impl.compute_query_embedding = lambda *a, **k: q.astype(np.float32)
        real, calls = s.backend_impl.search, []
        for mode in ("main", "efSearch=k"):
            def search(qq, k, complexity=64, _w=(mode != "main"), **kw):
                calls.append(k); return real(qq, k, complexity=max(complexity, k) if _w else complexity, **kw)
            s.backend_impl.search = search
            for name, m in (("no filter", n), ("fifty", 50), ("five", 5), ("absent", 0)):
                f = None if name == "no filter" else {"file_name": {"==": name}}
                calls.clear(); t = time.time(); res = s.search("q", top_k=5, metadata_filters=f); t = time.time() - t
                distinct, total, reqs = ask(["__STATS__"])
                print(f"{n}, {mode}, {name}({m}), {len(res)}, {calls}, {distinct}, {distinct / n:.0%}, {total}, {t:.1f}", flush=True)
        s.cleanup(); del s
    finally:
        try: ask(["__QUIT__"])
        except Exception: srv.kill()
        srv.wait(10)
