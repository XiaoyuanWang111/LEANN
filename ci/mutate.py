"""mutate.py <name> <shard> <shards>: put one defect at a time into envs/<name> and run the tests that should notice it."""
import importlib.util, re, subprocess, sys, time
from pathlib import Path
name, shard, shards = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tree = Path("trees") / name
at = lambda module: Path(importlib.util.find_spec(module).origin).parent
API, FLT = at("leann") / "api.py", at("leann") / "metadata_filter.py"
HNSW, IVF = at("leann_backend_hnsw") / "hnsw_backend.py", at("leann_backend_ivf") / "ivf_backend.py"
R, K, H = "tests/test_metadata_filter_recall.py", "tests/test_metadata_filter_topk.py", "tests/test_hybrid_search_fusion.py"
ALL = [K, H, R]
M = [
 ("margin 1", API, "_FILTER_MARGIN = 2", "_FILTER_MARGIN = 1"),
 ("complexity does not grow", API, "query_embedding, pool, complexity=pool, **backend_kwargs", "query_embedding, pool, complexity=complexity, **backend_kwargs"),
 ("no second walk", API, 'if len(results["labels"][0]) < top_k and pool < total:', "if False:"),
 ("pool ignores the share of matches", API, "pool = max(pool, _FILTER_MARGIN * top_k * total // len(matching))", "pool = max(pool, top_k)"),
 ("pool ignores the complexity", API, "pool = min(total, max(top_k, complexity))", "pool = min(total, top_k)"),
 ("walk keeps too many", API, "hits = [hit for hit in ranked if hit[0] in matching][:top_k]", "hits = [hit for hit in ranked if hit[0] in matching]"),
 ("walk keeps other passages", API, "hits = [hit for hit in ranked if hit[0] in matching][:top_k]", "hits = ranked[:top_k]"),
 ("stored index reads everything first", API, 'if not backend_kwargs["recompute_embeddings"]:', "if False:"),
 ("recompute index searches first", API, 'if not backend_kwargs["recompute_embeddings"]:', "if True:"),
 ("too few nearest are enough", API, '            if len(results["labels"][0]) >= top_k:\n                return results', '            if results["labels"][0]:\n                return results'),
 ("no matches still divides", API, '        if not matching:\n            return {"labels": [[]], "distances": [[]]}\n', ""),
 ("server started without matches", API, "if effective_recompute and metadata_filters:", "if False:"),
 ("empty search not logged", API, "                    if self._query_log_path:\n                        self._log_query(query, query_embedding, top_k, [])\n                    return []", "                    return []"),
 ("bm25 not filtered", API, "self._bm25_search(query, top_k, metadata_filters)", "self._bm25_search(query, top_k)"),
 ("hybrid bm25 not filtered", API, "self._bm25_search(query, candidates, metadata_filters)", "self._bm25_search(query, candidates)"),
 ("bm25 asks once", API, "            if len(hits) >= top_k or len(ranked) < limit:", "            if True:"),
 ("bm25 keeps too many", API, "                return hits[:top_k]\n", "                return hits\n"),
 ("bm25 reads everything", API, "metadata_filters, among=[result.id for result in ranked]", "metadata_filters"),
 ("score filter asks once", API, "                if len(passed) >= top_k or len(ranked) < limit:", "                if True:"),
 ("score filter keeps too many", API, "                    return passed[:top_k]", "                    return passed"),
 ("score filter drops the others", API, "metadata_filters=passage_filters,", "metadata_filters=None,"),
 ("filter cached by identity", API, "        key = repr(metadata_filters)\n", "        key = metadata_filters\n"),
 ("filter never cached", API, "            self._last_filter = (key, matching)\n", "            pass\n"),
 ("partial check cached", API, "        if among is None:\n            logger", "        if True:\n            logger"),
 ("one passage file", API, "                        matching.add(passage_id)\n", "                        matching.add(passage_id)\n            break\n"),
 ("malformed line raises", API, "                    except ValueError as exc:\n                        self.filter_engine", "                    except KeyError as exc:\n                        self.filter_engine"),
 ("warns every time", FLT, "            self._warned.add(message)\n", ""),
 ("switch at 14", HNSW, "VISITS_PER_COMPLEXITY = 15", "VISITS_PER_COMPLEXITY = 14"),
 ("switch at 16", HNSW, "VISITS_PER_COMPLEXITY = 15", "VISITS_PER_COMPLEXITY = 16"),
 ("no server check", HNSW, "        if self.is_pruned and zmq_port is None:\n            return None", "        if False:\n            return None"),
 ("query not normalized", HNSW, '        query = query.astype(np.float32)\n        if self.distance_metric == "cosine":\n            query = normalize_l2(query)\n\n        # Lower', '        query = query.astype(np.float32)\n\n        # Lower'),
 ("no id map fallback", HNSW, "ids = self._id_map or [str(label) for label in range(self._index.ntotal)]", "ids = self._id_map"),
 ("batch overlaps", HNSW, "batch = labels[start : start + DISTANCE_BATCH]", "batch = labels[:DISTANCE_BATCH]"),
 ("failed passages kept", HNSW, "np.isfinite(distances) & (distances != 1e9)", "np.isfinite(distances)"),
 ("no error when all fail", HNSW, "            if not len(usable):", "            if False:"),
 ("stored l2 as product", HNSW, '            if self.distance_metric == "l2":\n                distances', "            if False:\n                distances"),
 ("sign not restored", HNSW, "else -distances[best]", "else distances[best]"),
 ("worst first", HNSW, "np.argsort(distances[usable], kind", "np.argsort(-distances[usable], kind"),
 ("ivf probes one list", IVF, "            nprobe=faiss.extract_index_ivf(self._index).nlist,\n", ""),
 ("ivf no selector", IVF, "            sel=faiss.IDSelectorBatch(np.array(labels, dtype=np.int64)),\n", ""),
 ("ivf keeps padding", IVF, "        found = label_rows[0] >= 0\n", "        found = label_rows[0] >= -1\n"),
 ("ivf not normalized", IVF, '        query = query.astype(np.float32)\n        if self.distance_metric == "cosine":\n            query = _normalize_l2(query)\n        labels', "        query = query.astype(np.float32)\n        labels"),
]
if len(sys.argv) > 4:  # --check: every text to replace occurs once
    for title, path, old, new in M:
        count = path.read_text(encoding="utf-8").count(old)
        if count != 1: print("NOT UNIQUE", title, count)
    sys.exit(print(len(M), "mutants checked"))
survived = []
def run():
    r = subprocess.run([sys.executable, "-B", "-m", "pytest", "-p", "no:cacheprovider", "-o", "addopts=", "--timeout=120", "--tb=line", "-x", "-q", *ALL],
                       cwd=tree, capture_output=True, text=True)
    found = re.findall(r"^(?:FAILED|ERROR) (\S+)", r.stdout, re.M)
    return found[0].split("::", 1)[-1] if found else ("SURVIVED" if r.returncode == 0 else r.stdout[-400:] + r.stderr[-200:])
print("no mutant |", run(), flush=True)
for i, (title, path, old, new) in enumerate(M):
    if i % shards != shard % shards: continue
    source = path.read_text(encoding="utf-8"); assert source.count(old) == 1, (title, source.count(old))
    start = time.time(); path.write_text(source.replace(old, new), encoding="utf-8")
    try: verdict = run()
    finally: path.write_text(source, encoding="utf-8")
    if verdict == "SURVIVED": survived.append(title)
    print(f"{i} | {title} | {verdict} | {time.time() - start:.0f}s", flush=True)
print("SURVIVED:", survived or "none")
