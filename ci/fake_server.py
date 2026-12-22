"""Stands in for hnsw_embedding_server: answers from a .npy file and counts what it was asked for."""
import sys
import msgpack, numpy as np, zmq
vecs = np.load(sys.argv[1]); port = int(sys.argv[2])
sock = zmq.Context().socket(zmq.REP); sock.bind(f"tcp://127.0.0.1:{port}")
seen, total, reqs = set(), 0, 0
while True:
    r = msgpack.unpackb(sock.recv())
    if r == ["__STATS__"]:
        sock.send(msgpack.packb([len(seen), total, reqs])); seen, total, reqs = set(), 0, 0; continue
    if r == ["__QUIT__"]:
        sock.send(msgpack.packb([])); break
    dist = len(r) == 2 and isinstance(r[0], list) and isinstance(r[1], list)
    ids = r[0] if isinstance(r[0], list) else r
    if len(ids) == 1 and isinstance(ids[0], list): ids = ids[0]
    seen.update(ids); total += len(ids); reqs += 1
    e = vecs[ids]
    if dist: out = [(-(e @ np.array(r[1], dtype=np.float32))).tolist()]
    else: out = [[len(ids), vecs.shape[1]], e.ravel().tolist()]
    sock.send(msgpack.packb(out, use_single_float=True))
