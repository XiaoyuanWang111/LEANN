"""Two-level HNSW search: ``pq_bytes`` stores PQ codes at build time, ``prune_ratio`` uses them.

The faiss fork scores each step's unvisited neighbors with the PQ codes and asks the embedding
server to recompute only the most promising ones (LEANN paper, section 4.1). These tests run the
real HNSW embedding server with a model-free embedder (tests/support/vector_text_hnsw_server.py,
each passage text spells out its own vector) and count the texts it is asked to embed.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("leann_backend_hnsw")

DIM = 4  # the support server's dimension
QUERY = "0.9,-0.4,0.3,0.6"


def _corpus(n: int, seed: int) -> list[str]:
    """Passages with norms between about 0.25 and 2, since inner-product models such as
    contriever do not normalize their embeddings."""
    rng = np.random.default_rng(seed)
    vectors = rng.standard_normal((n, DIM)) * rng.uniform(0.25, 1.0, (n, 1))
    return [",".join(f"{v:.4f}" for v in row) for row in vectors]


def _vectors(texts: list[str]) -> np.ndarray:
    return np.array([[float(v) for v in t.split(",")] for t in texts], dtype=np.float32)


def _exact_top(texts: list[str], k: int, metric: str = "mips", query: str = QUERY) -> list[str]:
    vectors = _vectors(texts)
    if metric == "cosine":
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    scores = vectors @ _vectors([query])[0]
    return [str(i) for i in np.argsort(-scores, kind="stable")[:k]]


@pytest.fixture
def embed_log(tmp_path, monkeypatch) -> Path:
    """Serve recompute requests with the model-free embedder; return the file that logs how
    many texts each request held."""
    from leann import searcher_base
    from leann.embedding_server_manager import EmbeddingServerManager

    support = str(Path(__file__).resolve().parent / "support")
    existing = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", support + (os.pathsep + existing if existing else ""))
    log = tmp_path / "embedded.log"
    monkeypatch.setenv("LEANN_TEST_EMBED_LOG", str(log))
    # With the server's cache, a search embeds only what no earlier search did.
    monkeypatch.setenv("LEANN_HNSW_EMBEDDING_CACHE_MB", "0")
    monkeypatch.setattr(
        searcher_base,
        "EmbeddingServerManager",
        lambda backend_module_name: EmbeddingServerManager("vector_text_hnsw_server"),
    )
    return log


def _build(path: Path, texts: list[str], vectors=None, **backend_kwargs) -> str:
    from leann.api import LeannBuilder

    builder = LeannBuilder(
        backend_name="hnsw",
        embedding_model="vector-text",
        dimensions=DIM,
        is_recompute=True,
        num_threads=1,
        **backend_kwargs,
    )
    for text in texts:
        builder.add_text(text)
    vectors = _vectors(texts) if vectors is None else vectors
    builder.build_index_from_arrays(str(path), [str(i) for i in range(len(texts))], vectors)
    return str(path)


def _search(searcher, log: Path, **kwargs) -> tuple[list[str], int]:
    """Top-5 passage ids and the number of texts the server embedded for this search."""
    log.unlink(missing_ok=True)
    results = searcher.search(QUERY, top_k=5, complexity=32, **kwargs)
    embedded = sum(int(line) for line in log.read_text().split())
    return [r.id for r in results], embedded


@pytest.mark.parametrize("is_compact", [True, False])
@pytest.mark.parametrize("strategy", ["global", "local", "proportional"])
def test_prune_ratio_recomputes_fewer_passages_and_keeps_the_top_k(
    tmp_path, embed_log, is_compact, strategy
):
    from leann.api import LeannSearcher

    texts = _corpus(600, seed=0)
    index = _build(tmp_path / "pq.leann", texts, is_compact=is_compact, pq_bytes=DIM + 1)

    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        full_ids, full_count = _search(searcher, embed_log)
        pruned_ids, pruned_count = _search(
            searcher, embed_log, prune_ratio=0.5, pruning_strategy=strategy
        )

    assert full_ids == pruned_ids == _exact_top(texts, 5)
    # This corpus recomputes 60% (global), 65% (local) and 66% (proportional) of the unpruned count.
    assert pruned_count < 0.8 * full_count


def test_prune_ratio_with_a_wider_beam(tmp_path, embed_log):
    from leann.api import LeannSearcher

    texts = _corpus(600, seed=0)
    index = _build(tmp_path / "pq.leann", texts, pq_bytes=DIM + 1)
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        ids, _ = _search(
            searcher, embed_log, prune_ratio=0.5, pruning_strategy="proportional", beam_width=4
        )
    assert ids == _exact_top(texts, 5)


def test_pq_codes_change_nothing_until_prune_ratio_is_set(tmp_path, embed_log):
    from leann.api import LeannSearcher

    texts = _corpus(600, seed=1)
    plain = _build(tmp_path / "plain.leann", texts)
    with_pq = _build(tmp_path / "pq.leann", texts, pq_bytes=2)

    # The codes live in their own files; the graph is the same.
    assert (tmp_path / "plain.index").read_bytes() == (tmp_path / "pq.index").read_bytes()
    searches = []
    for index in (plain, with_pq):
        with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
            searches.append(_search(searcher, embed_log))
    assert searches[0] == searches[1]


REBUILD = (
    "Rebuild the index with --pq-bytes N (`leann build <name> --docs <folders> --pq-bytes N "
    "--force`, or pq_bytes=N in LeannBuilder), or set prune_ratio=0."
)
ADD_PASSAGES = (
    "Set prune_ratio=0, or add passages: the next update that rebuilds the graph with at least "
    "256 of them stores codes."
)


def _assert_prune_ratio_refused(searcher, reason: str, remedy: str = REBUILD) -> None:
    """``prune_ratio`` fails with the reason and the remedy, from search and from ask."""
    from leann.api import LeannChat

    chat = LeannChat("", llm_config={"type": "simulated"}, searcher=searcher)
    for call in (searcher.search, chat.ask):
        with pytest.raises(ValueError) as error:
            call(QUERY, top_k=5, prune_ratio=0.5)
        message = str(error.value)
        assert reason in message
        assert message.endswith(f". {remedy}")


def test_prune_ratio_without_pq_codes_is_an_error(tmp_path, embed_log):
    from leann.api import LeannSearcher

    texts = _corpus(300, seed=2)
    index = _build(tmp_path / "plain.leann", texts)
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        # At prune_ratio 0 every strategy searches as global does, with codes or without.
        assert _search(searcher, embed_log, pruning_strategy="local")[0] == _exact_top(texts, 5)
        _assert_prune_ratio_refused(
            searcher,
            "prune_ratio requires an index built with --pq-bytes N, and this index was built "
            "without PQ codes.",
        )


@pytest.mark.parametrize(
    ("build_kwargs", "message"),
    [({"is_recompute": False}, "is_recompute"), ({"distance_metric": "l2"}, "not l2")],
)
def test_pq_bytes_is_refused_where_it_cannot_help(build_kwargs, message):
    from leann_backend_hnsw.hnsw_backend import HNSWBuilder

    with pytest.raises(ValueError, match=message):
        HNSWBuilder(pq_bytes=4, **build_kwargs)


@pytest.mark.parametrize("pq_bytes", [8, 0])
def test_pq_bytes_is_refused_by_other_backends(pq_bytes):
    from leann.api import LeannBuilder

    with pytest.raises(ValueError, match="hnsw backend only"):
        LeannBuilder(backend_name="ivf", embedding_model="vector-text", pq_bytes=pq_bytes)


@pytest.mark.parametrize("passages", [300, 200])  # enough for codes, and too few
@pytest.mark.parametrize(
    "pq_bytes",
    [
        -1,
        0,
        1,  # no chunk left for the passage beside the norm's
        DIM + 2,  # more chunks than the passage has dimensions
    ],
)
def test_a_pq_size_that_no_passage_can_have_is_refused(tmp_path, passages, pq_bytes):
    with pytest.raises(ValueError, match="pq_bytes must be between 2 and 5 for 4-dimensional"):
        _build(tmp_path / "pq.leann", _corpus(passages, seed=5), pq_bytes=pq_bytes)


def test_write_pq_files_refuses_fewer_passages_than_centroids(tmp_path):
    from leann_backend_hnsw.pq_codes import write_pq_files

    with pytest.raises(ValueError, match="PQ codes need at least 256 passages, got 255"):
        write_pq_files(_vectors(_corpus(255, seed=5)), tmp_path, "pq", DIM + 1)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("entry", ["build_index", "build_index_from_arrays"])
def test_a_build_with_fewer_than_256_passages_stores_no_codes(
    tmp_path, embed_log, monkeypatch, caplog, entry
):
    import leann.api as api
    from leann.api import LeannBuilder, LeannSearcher

    if entry == "build_index":
        monkeypatch.setattr(api, "compute_embeddings", lambda texts, *a, **k: _vectors(texts))
        monkeypatch.setattr(
            LeannBuilder,
            "build_index_from_arrays",
            lambda self, path, ids, vectors: self.build_index(path),
        )

    warning = (
        "The graph is built without PQ codes: it has 255 passages, and the codes need at least 256."
    )
    texts = _corpus(256, seed=18)

    def build_too_few() -> None:
        caplog.clear()
        index = _build(tmp_path / "pq.leann", texts[:255], pq_bytes=DIM + 1)
        assert warning in caplog.text
        assert _pq_state(index) == ({}, None)
        with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
            assert _search(searcher, embed_log)[0] == _exact_top(texts[:255], 5)
            _assert_prune_ratio_refused(
                searcher,
                "prune_ratio requires PQ codes that match the index, and this index has none: its "
                "graph was built with 255 passages, and the codes need at least 256.",
                ADD_PASSAGES,
            )

    build_too_few()

    caplog.clear()
    index = _build(tmp_path / "pq.leann", texts, pq_bytes=DIM + 1)
    assert "without PQ codes" not in caplog.text
    files, record = _pq_state(index)
    assert len(files) == 3 and record and record["count"] == 256
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        assert _search(searcher, embed_log, prune_ratio=0.5)[0] == _exact_top(texts, 5)

    # Over an index with codes: they belong to the graph that this build replaces.
    build_too_few()


def test_a_code_file_cut_short_is_refused(tmp_path, embed_log):
    from leann.api import LeannSearcher
    from leann_backend_hnsw.pq_codes import pq_paths

    texts = _corpus(300, seed=4)
    index = _build(tmp_path / "pq.leann", texts, pq_bytes=DIM + 1)
    # The header counts every passage of the graph, and the last code is missing. The fork's
    # loader would abort the process on the short read, so the codes are not loaded at all.
    _, codes_file, _ = pq_paths(tmp_path, "pq")
    with open(codes_file, "r+b") as f:
        f.truncate(codes_file.stat().st_size - (DIM + 1))
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        assert _search(searcher, embed_log)[0] == _exact_top(texts, 5)
        _assert_prune_ratio_refused(
            searcher, "the PQ codes file pq_pq_compressed.bin of this index is incomplete"
        )


def _update(monkeypatch, index: str, texts: list[str], remove=None, **backend_kwargs) -> None:
    """``update_index`` with the model-free embedder, as ``leann build`` runs it on new files."""
    import leann.api as api
    from leann.api import LeannBuilder

    monkeypatch.setattr(api, "compute_embeddings", lambda texts, *a, **k: _vectors(texts))
    updater = LeannBuilder(
        backend_name="hnsw",
        embedding_model="vector-text",
        dimensions=DIM,
        is_recompute=True,
        is_compact=False,
        **backend_kwargs,
    )
    for text in texts:
        updater.add_text(text)
    updater.update_index(index, remove_passage_ids=remove)


def _edit_meta(index: str, edit) -> None:
    meta_path = Path(f"{index}.meta.json")
    meta = json.loads(meta_path.read_text())
    edit(meta)
    meta_path.write_text(json.dumps(meta))


def _add_passages_as_0_3_9_does(index: str, texts: list[str], added: list[str]) -> None:
    """LEANN 0.3.9 has no PQ codes: it adds passages to the graph alone and writes the metadata
    back with every key it read, the record of the codes included."""
    from leann_backend_hnsw.pq_codes import pq_paths

    kept = json.loads(Path(f"{index}.meta.json").read_text())
    codes = {path: path.read_bytes() for path in pq_paths(Path(index).parent, "pq")}
    _build(Path(index), texts + added, is_compact=False)
    for path, data in codes.items():
        path.write_bytes(data)

    def restore_record(meta):
        meta["pq_codes"] = kept["pq_codes"]
        meta["backend_kwargs"]["pq_bytes"] = kept["backend_kwargs"]["pq_bytes"]

    _edit_meta(index, restore_record)


def _use_the_codebook_of(index_dir: Path, other_dir: Path) -> None:
    from leann_backend_hnsw.pq_codes import pq_paths

    pivots, _, norm = pq_paths(index_dir, "pq")
    other_pivots, _, other_norm = pq_paths(other_dir, "pq")
    pivots.write_bytes(other_pivots.read_bytes())
    norm.write_bytes(other_norm.read_bytes())


@pytest.mark.parametrize(
    ("damage", "reason"),
    [
        (
            "added by 0.3.9",
            "the PQ codes of this index no longer match it: the codes file holds 300 codes, the "
            "metadata records 300, and the graph has 302 passages (passages were added without "
            "codes, for example by LEANN 0.3.9).",
        ),
        (
            "codebook of another build",
            "the PQ codebook of this index is not the one its metadata records",
        ),
        ("no record", "the metadata of this index does not record its PQ codes"),
        (
            "newer format",
            "the PQ codes of this index are in format 2, and this version of LEANN reads format 1",
        ),
    ],
)
def test_codes_that_do_not_match_the_index_turn_off_pruning_only(
    tmp_path, embed_log, damage, reason
):
    from leann.api import LeannSearcher

    texts = _corpus(300, seed=6)
    index = _build(tmp_path / "pq.leann", texts, is_compact=False, pq_bytes=DIM + 1)
    if damage == "added by 0.3.9":
        added = ["4.5,-2.0,1.5,3.0", "0.1,0.1,0.1,0.1"]
        _add_passages_as_0_3_9_does(index, texts, added)
        texts = texts + added
    elif damage == "codebook of another build":
        _build(tmp_path / "other" / "pq.leann", _corpus(300, seed=7), pq_bytes=DIM + 1)
        _use_the_codebook_of(tmp_path, tmp_path / "other")
    elif damage == "no record":
        _edit_meta(index, lambda meta: meta.pop("pq_codes", None))
    else:
        _edit_meta(index, lambda meta: meta.setdefault("pq_codes", {}).update(format=2))

    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        assert _search(searcher, embed_log)[0] == _exact_top(texts, 5)
        _assert_prune_ratio_refused(
            searcher, f"prune_ratio requires PQ codes that match the index, and {reason}"
        )


@pytest.mark.parametrize("stopped", ["writing the codes", "building the graph"])
def test_a_stopped_rebuild_never_pairs_codes_with_another_codebook(
    tmp_path, embed_log, monkeypatch, stopped
):
    import leann_backend_hnsw.hnsw_backend as hnsw_backend
    import leann_backend_hnsw.pq_codes as pq_codes
    from leann.api import LeannSearcher

    old_texts, new_texts = _corpus(300, seed=8), _corpus(300, seed=9)
    index = _build(tmp_path / "pq.leann", old_texts, pq_bytes=DIM + 1)

    with monkeypatch.context() as patch:
        if stopped == "writing the codes":

            def failing_open(path, *args, **kwargs):
                if "_pq_compressed" in str(path):
                    raise OSError("disk full")
                return open(path, *args, **kwargs)

            patch.setattr(pq_codes, "open", failing_open, raising=False)
        else:
            write_pq_files = hnsw_backend.write_pq_files

            def write_then_fail(*args):
                write_pq_files(*args)
                raise OSError("stopped while building the graph")

            patch.setattr(hnsw_backend, "write_pq_files", write_then_fail)
        with pytest.raises(OSError):
            _build(tmp_path / "pq.leann", new_texts, pq_bytes=DIM + 1)

    # The new codebook is on disk beside the old graph and metadata (and the new passages, which
    # the build writes first): search still runs, and pruning is refused until a rebuild completes.
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        assert len(_search(searcher, embed_log)[0]) == 5
        _assert_prune_ratio_refused(
            searcher, "the PQ codebook of this index is not the one its metadata records"
        )

    # A rebuild with another size replaces the codebook and the codes together.
    _build(tmp_path / "pq.leann", new_texts, pq_bytes=3)
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        assert _search(searcher, embed_log, prune_ratio=0.5)[0] == _exact_top(new_texts, 5)


@pytest.mark.parametrize(
    ("stored", "requested", "message"),
    [
        (DIM + 1, 3, "was built with pq_bytes=5"),
        (DIM + 1, 0, "was built with pq_bytes=5"),
        (None, 3, "was built without pq_bytes"),
    ],
)
def test_update_with_another_pq_size_is_refused(
    tmp_path, embed_log, monkeypatch, stored, requested, message
):
    texts = _corpus(300, seed=10)
    build_kwargs = {"pq_bytes": stored} if stored else {}
    index = _build(tmp_path / "pq.leann", texts, is_compact=False, **build_kwargs)
    before = {f.name: f.read_bytes() for f in tmp_path.iterdir()}

    with pytest.raises(ValueError, match=f"{message}.*rebuild it with --pq-bytes {requested}"):
        _update(monkeypatch, index, ["0.1,0.2,0.3,0.4"], pq_bytes=requested)
    assert {f.name: f.read_bytes() for f in tmp_path.iterdir()} == before


@pytest.mark.parametrize("is_compact", [True, False])
def test_pruned_search_never_returns_a_removed_passage(
    tmp_path, embed_log, monkeypatch, is_compact
):
    from leann.api import LeannSearcher

    texts = _corpus(600, seed=11)
    queries = _corpus(3, seed=12)
    nearest = {query: _exact_top(texts, 1, query=query)[0] for query in queries}
    index = _build(
        tmp_path / "pq.leann", texts, is_compact=is_compact, pq_bytes=DIM + 1, rebuild_share=1
    )

    def results():
        with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
            return {
                (strategy, beam_width, batch_size, query): [
                    r.id
                    for r in searcher.search(
                        query,
                        top_k=5,
                        complexity=32,
                        prune_ratio=0.5,
                        pruning_strategy=strategy,
                        beam_width=beam_width,
                        batch_size=batch_size,
                    )
                ]
                for strategy in ("global", "local", "proportional")
                for beam_width in (1, 4)
                for batch_size in (0, 16)
                for query in queries
            }

    # Before the removal every one of these searches scores and returns its nearest passage.
    assert all(ids[0] == nearest[key[-1]] for key, ids in results().items())
    removed = set(nearest.values())
    _update(monkeypatch, index, [], remove=sorted(removed))
    assert all(len(ids) == 5 and not removed & set(ids) for ids in results().values())


def _pq_state(index: str) -> tuple[dict[str, bytes], dict | None]:
    """The PQ files beside an index, and what its metadata records of them."""
    from leann_backend_hnsw.pq_codes import pq_paths

    paths = [path for path in pq_paths(Path(index).parent, "pq") if path.exists()]
    meta = json.loads(Path(f"{index}.meta.json").read_text())
    assert meta["backend_kwargs"]["pq_bytes"] == DIM + 1
    assert "pq_codes" not in meta or meta["pq_codes"]
    return {path.name: path.read_bytes() for path in paths}, meta.get("pq_codes")


def _live_top(live: dict[str, str], metric: str = "mips") -> list[str]:
    ids = list(live)
    return [ids[int(i)] for i in _exact_top(list(live.values()), 5, metric)]


@pytest.mark.parametrize("strategy", ["global", "local", "proportional"])
@pytest.mark.parametrize(
    ("metric", "best"),
    [
        # Longer than every passage of the build: the best match for QUERY by inner product.
        ("mips", "4.5,-2.0,1.5,3.0"),
        # Short but along QUERY: the best match by cosine only.
        ("cosine", "0.09,-0.04,0.03,0.06"),
    ],
)
def test_pruned_search_finds_the_live_passages_beside_and_in_the_graph(
    tmp_path, embed_log, monkeypatch, strategy, metric, best
):
    from leann.api import LeannSearcher

    texts = _corpus(600, seed=0)
    index = _build(
        tmp_path / "pq.leann", texts, distance_metric=metric, pq_bytes=DIM + 1, rebuild_share=1
    )
    built = _pq_state(index)
    removed = _exact_top(texts, 3, metric)
    added = [best, *_corpus(5, seed=13)]
    _update(monkeypatch, index, added, remove=removed)
    live = {str(i): text for i, text in enumerate(texts + added) if str(i) not in removed}

    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        full_ids, full_count = _search(searcher, embed_log)
        pruned_ids, pruned_count = _search(
            searcher, embed_log, prune_ratio=0.5, pruning_strategy=strategy
        )
    assert full_ids == pruned_ids == _live_top(live, metric)
    assert pruned_ids[0] == "600"
    assert pruned_count < 0.8 * full_count
    # The graph is as built, and so are its codes.
    assert _pq_state(index) == built


@pytest.mark.parametrize("is_compact", [True, False])
@pytest.mark.parametrize("metric", ["mips", "cosine"])
def test_a_graph_rebuild_replaces_the_codes_with_the_graph(
    tmp_path, embed_log, monkeypatch, metric, is_compact
):
    from leann.api import LeannSearcher
    from leann_backend_hnsw.hnsw_backend import normalize_l2

    texts, added = _corpus(300, seed=14), _corpus(5, seed=15)
    options = {"distance_metric": metric, "is_compact": is_compact, "pq_bytes": DIM + 1}
    index = _build(tmp_path / "pq.leann", texts, rebuild_share=0, **options)
    built = _pq_state(index)
    # As many added as removed: by their count alone the old codes would fit the new graph.
    _update(monkeypatch, index, added, remove=[str(i) for i in range(5)])

    vectors = _vectors(texts[5:] + added)
    if metric == "cosine":
        # An update normalizes what it embeds, and the builder normalizes that again, which can
        # change last digits: the fresh build gets the same input.
        vectors = normalize_l2(vectors)
    fresh = _build(tmp_path / "fresh" / "pq.leann", texts[5:] + added, vectors, **options)
    assert _pq_state(index) == _pq_state(fresh)
    assert not set(_pq_state(index)[0].values()) & set(built[0].values())
    live = {str(i): text for i, text in enumerate(texts + added) if i >= 5}
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        assert _search(searcher, embed_log, prune_ratio=0.5)[0] == _live_top(live, metric)


def test_an_index_loses_its_codes_below_256_passages_and_gets_them_back(
    tmp_path, embed_log, monkeypatch, caplog
):
    from leann.api import LeannSearcher

    texts = _corpus(270, seed=16)
    index = _build(tmp_path / "pq.leann", texts[:260], pq_bytes=DIM + 1, rebuild_share=0)
    live = {str(i): text for i, text in enumerate(texts[:260])}

    def update(added=(), remove=(), **options):
        for passage_id in remove:
            del live[passage_id]
        live.update((str(texts.index(text)), text) for text in added)
        _update(monkeypatch, index, list(added), remove=list(remove), **options)

    update(remove=[str(i) for i in range(10)])
    assert "The graph is built without PQ codes: it has 250 passages" in caplog.text
    assert _pq_state(index) == ({}, None)
    none_stored = "its graph was built with 250 passages, and the codes need at least 256."
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        assert _search(searcher, embed_log)[0] == _live_top(live)
        _assert_prune_ratio_refused(searcher, none_stored, ADD_PASSAGES)

    # 256 passages, 6 of them beside the graph: now a build with --pq-bytes works as well.
    update(texts[260:266], rebuild_share=1)
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        _assert_prune_ratio_refused(searcher, none_stored, REBUILD)
    update(remove=["10"])
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        assert _search(searcher, embed_log)[0] == _live_top(live)
        _assert_prune_ratio_refused(searcher, none_stored, ADD_PASSAGES)

    update(texts[266:267], rebuild_share=0)
    assert len(live) == 256
    fresh = _build(tmp_path / "fresh" / "pq.leann", list(live.values()), pq_bytes=DIM + 1)
    assert _pq_state(index) == _pq_state(fresh)
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        assert _search(searcher, embed_log, prune_ratio=0.5)[0] == _live_top(live)


@pytest.mark.parametrize(
    ("left", "moved"),
    [(295, 1), (295, 2), (295, 3), (295, 4), (295, 5), (255, 1), (255, 2)],
)
def test_a_graph_swap_stopped_between_its_files_is_finished_by_the_next_update(
    tmp_path, embed_log, monkeypatch, left, moved
):
    """The swap moves the graph, its ID map and three PQ files (none for 255 passages)."""
    from leann.api import LeannSearcher
    from leann_backend_hnsw import hnsw_backend

    texts = _corpus(300, seed=17)
    index = _build(tmp_path / "pq.leann", texts, pq_bytes=DIM + 1, rebuild_share=0)
    built = _pq_state(index)
    moves = []

    class StopAfterMoves:
        def __getattr__(self, name):
            return getattr(os, name)

        def replace(self, src, dst):
            os.replace(src, dst)
            if Path(f"{index}.rebuilding").exists():
                moves.append(Path(dst).name)
                if len(moves) == moved:
                    raise RuntimeError("stopped in the swap")

    with monkeypatch.context() as patch:
        patch.setattr(hnsw_backend, "os", StopAfterMoves())
        with pytest.raises(RuntimeError, match="stopped in the swap"):
            _update(monkeypatch, index, [], remove=[str(i) for i in range(300 - left)])
    assert len(moves) == moved
    assert _pq_state(index)[1] == built[1]
    with pytest.raises(RuntimeError, match="update_index"):
        LeannSearcher(index, enable_warmup=False, use_daemon=False)

    _update(monkeypatch, index, [])  # nothing to change: it finishes the swap
    live = {str(i): text for i, text in enumerate(texts) if i >= 300 - left}
    with LeannSearcher(index, enable_warmup=False, use_daemon=False) as searcher:
        prune_ratio = 0.5 if left == 295 else 0.0
        assert _search(searcher, embed_log, prune_ratio=prune_ratio)[0] == _live_top(live)
    if left == 295:
        fresh = _build(tmp_path / "fresh" / "pq.leann", list(live.values()), pq_bytes=DIM + 1)
        assert _pq_state(index) == _pq_state(fresh)
    else:
        assert _pq_state(index) == ({}, None)
