import hashlib
import io
import logging
import os
import platform
import shutil
import time
from pathlib import Path
from typing import Any, Callable, Literal, NamedTuple, Optional

import numpy as np
from leann.index_offsets import replace_file
from leann.interface import (
    LeannBackendBuilderInterface,
    LeannBackendFactoryInterface,
    LeannBackendSearcherInterface,
)
from leann.registry import register_backend
from leann.searcher_base import BaseSearcher

from .convert_to_csr import convert_hnsw_graph_to_csr, prune_hnsw_embeddings_inplace
from .pq_codes import PQ_CENTROIDS, check_pq_bytes, check_pq_codes, pq_paths, write_pq_files

logger = logging.getLogger(__name__)

PRUNE_REMEDY = (
    "Rebuild the index with --pq-bytes N (`leann build <name> --docs <folders> --pq-bytes N "
    "--force`, or pq_bytes=N in LeannBuilder), or set prune_ratio=0."
)
# For an index with pq_bytes and too few passages for any codes.
TOO_FEW_PASSAGES_REMEDY = (
    "Set prune_ratio=0, or add passages: the next update that rebuilds the graph with at least "
    f"{PQ_CENTROIDS} of them stores codes."
)


def get_metric_map():
    from . import faiss  # type: ignore

    return {
        "mips": faiss.METRIC_INNER_PRODUCT,
        "l2": faiss.METRIC_L2,
        "cosine": faiss.METRIC_INNER_PRODUCT,
    }


def normalize_l2(data: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(data, axis=1, keepdims=True)
    norms[norms == 0] = 1  # Avoid division by zero
    return data / norms


class SideState(NamedTuple):
    """The changes that ``LeannBuilder.update_index()`` keeps beside an HNSW graph until a rebuild.

    A removed passage keeps its graph label, so searches still route through it, and the vector
    that label stood for, so the routing needs no passage text; searches never return it. An
    added passage is not inserted into the graph: searches score it exactly. Vectors are stored
    as the graph indexes them (L2-normalized for cosine).
    """

    dead_labels: np.ndarray  # int64, sorted
    dead_vectors: np.ndarray  # float32, one row per dead label
    buffer_ids: np.ndarray  # str, passage IDs
    buffer_vectors: np.ndarray  # float32, one row per buffered passage


def side_state_path(index_path: str | Path) -> Path:
    """The file that holds the index's side state, ``<name>.leann.side.npz``."""
    path = Path(index_path)
    return path.with_name(f"{path.name}.side.npz")


def staged_side_state_path(index_path: str | Path) -> Path:
    """An update's new side state, until the metadata that records it replaces the old."""
    path = side_state_path(index_path)
    return path.with_name(f"{path.name}.new")


def rebuild_marker_path(index_path: str | Path) -> Path:
    """Exists while an update replaces files that must change together, and after a crash."""
    path = Path(index_path)
    return path.with_name(f"{path.name}.rebuilding")


def _cli_rebuild_command(index_path: str | Path) -> Optional[str]:
    """The command that rebuilds an index that `leann build` made (in .leann/indexes/<name>/)
    from its folders with its stored build options, or None for an index built in Python."""
    path = Path(index_path)
    if path.name == "documents.leann" and path.parent.parent.name == "indexes":
        return f"`leann rebuild {path.parent.name} --force`"
    return None


def unfinished_update_message(index_path: str | Path) -> str:
    """Why an index with the marker cannot be opened, and the command that finishes it."""
    path = Path(index_path)
    command = _cli_rebuild_command(path)
    if command:
        remedy = f"{command}, which rebuilds it from its folders with its stored build options"
    else:
        remedy = (
            f"LeannBuilder.update_index({str(path)!r}) with nothing to add, which rebuilds the "
            "graph from the passage store, or by building the index again"
        )
    return (
        f"An update of {path} stopped while it replaced files that change together (the graph, "
        f"or the passage store), so the index cannot be opened until that update is finished. "
        f"Finish it with {remedy}."
    )


def _empty_side_state(dim: int) -> SideState:
    no_vectors = np.zeros((0, dim), dtype=np.float32)
    return SideState(np.zeros(0, dtype=np.int64), no_vectors, np.zeros(0, dtype=str), no_vectors)


def load_side_state(
    index_path: str | Path, dim: int, record: Optional[dict], ntotal: Optional[int] = None
) -> SideState:
    """Read the side state that the metadata's ``record`` describes (``side_state`` in the
    metadata; None when the graph has none), refusing a side file that does not match it.

    The record is the update's commit: the side file it names is the committed one, or the
    staged one when an update stopped between writing the metadata and renaming the file.
    """
    path = side_state_path(index_path)
    command = _cli_rebuild_command(index_path)
    remedy = (
        f"Rebuild the index with {command}."
        if command
        else "Build the index again (LeannBuilder.build_index)."
    )
    if record is None:
        if path.exists():
            raise RuntimeError(
                f"{path} holds updates that {index_path}'s metadata does not record; it "
                f"belongs to another graph, or another version of LEANN replaced the metadata. "
                f"{remedy}"
            )
        return _empty_side_state(dim)
    for candidate in (path, staged_side_state_path(index_path)):
        if candidate.exists():
            data = candidate.read_bytes()
            if hashlib.sha256(data).hexdigest() == record.get("sha256"):
                break
    else:
        problem = "does not match" if path.exists() else "is missing"
        raise RuntimeError(
            f"{path}, the updates beside {index_path}'s graph that its metadata records, "
            f"{problem}. {remedy}"
        )
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        state = SideState(*(arrays[name] for name in SideState._fields))
    if ntotal is not None and state.dead_labels.size and state.dead_labels[-1] >= ntotal:
        raise RuntimeError(f"{path} names graph labels that {index_path}'s graph does not have.")
    if ntotal is not None and ntotal != record.get("graph_labels"):
        raise RuntimeError(
            f"{path} was written for a graph of {record.get('graph_labels')} labels, and "
            f"{index_path}'s graph has {ntotal}; another version of LEANN changed the graph. "
            f"{remedy}"
        )
    return state


def stage_side_state(index_path: str | Path, state: SideState, graph_labels: int) -> dict:
    """Write an update's side state beside the committed one and return the record for the
    metadata. Until the metadata holds that record, readers keep reading the old state."""
    buffer = io.BytesIO()
    np.savez(buffer, **state._asdict())
    data = buffer.getvalue()
    replace_file(staged_side_state_path(index_path), data)
    return {
        "dead": int(state.dead_labels.size),
        "buffered": int(state.buffer_ids.size),
        "graph_labels": int(graph_labels),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def publish_side_state(index_path: str | Path) -> None:
    """After the metadata recording it is written, give the staged side state its name."""
    staged = staged_side_state_path(index_path)
    if staged.exists():
        os.replace(staged, side_state_path(index_path))


def stage_graph(
    index_path: str | Path, vectors: np.ndarray, ids: list[str], **build_kwargs
) -> Path:
    """Build a graph and label map for ``ids``, and the PQ codes of an index that has
    ``pq_bytes``, in a directory beside the index."""
    path = Path(index_path)
    staging_dir = path.with_name(f"{path.name}.rebuild")
    if staging_dir.exists():  # left by an update that stopped
        shutil.rmtree(staging_dir)
    try:
        HNSWBuilder(**build_kwargs).build(vectors, ids, str(staging_dir / path.name))
        for name in (f"{path.stem}.index", f"{path.stem}.ids.txt"):
            # Opened for writing: on Windows os.fsync needs a handle with write access.
            # write_pq_files() has synced the PQ files.
            with open(staging_dir / name, "r+b") as f:
                os.fsync(f.fileno())
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return staging_dir


def swap_in_graph(
    index_path: str | Path, staging_dir: Path, write_meta: Callable[[], None]
) -> None:
    """Replace the index's graph, label map and PQ codes with staged ones, drop its side state,
    and write the metadata (``write_meta``) that records none.

    Readers refuse the index while the marker exists, so a crash in between leaves an index
    that the next ``update_index()`` rebuilds from its passages.
    """
    path = Path(index_path)
    marker = rebuild_marker_path(path)
    marker.touch()
    for name in (f"{path.stem}.index", f"{path.stem}.ids.txt"):
        os.replace(staging_dir / name, path.with_name(name))
    # Under the marker too: the searcher cannot tell the codes of one graph from those of another
    # of the same size.
    for staged, current in zip(pq_paths(staging_dir, path.stem), pq_paths(path.parent, path.stem)):
        if staged.exists():
            os.replace(staged, current)
        else:
            current.unlink(missing_ok=True)
    side_state_path(path).unlink(missing_ok=True)
    staged_side_state_path(path).unlink(missing_ok=True)
    write_meta()
    marker.unlink()
    shutil.rmtree(staging_dir)


@register_backend("hnsw")
class HNSWBackend(LeannBackendFactoryInterface):
    @staticmethod
    def builder(**kwargs) -> LeannBackendBuilderInterface:
        return HNSWBuilder(**kwargs)

    @staticmethod
    def searcher(index_path: str, **kwargs) -> LeannBackendSearcherInterface:
        return HNSWSearcher(index_path, **kwargs)


class HNSWBuilder(LeannBackendBuilderInterface):
    def __init__(self, **kwargs):
        self.build_params = kwargs.copy()
        self.is_compact = self.build_params.setdefault("is_compact", True)
        self.is_recompute = self.build_params.setdefault("is_recompute", True)
        # graph_degree/complexity are the backend-neutral names that `leann build` and the
        # apps pass; FAISS's own M/efConstruction take precedence when given explicitly.
        self.M = self.build_params.setdefault("M", self.build_params.get("graph_degree", 32))
        self.efConstruction = self.build_params.setdefault(
            "efConstruction", self.build_params.get("complexity", 200)
        )
        # Graph construction makes no ZMQ calls, so on Linux it uses every core by default
        # even though leann pins OpenMP to one thread there for recompute searches (#208).
        # Elsewhere the process-wide OpenMP setting applies unless num_threads is given.
        self.num_threads = self.build_params.get("num_threads") or (
            os.cpu_count() if platform.system() == "Linux" else None
        )
        self.distance_metric = self.build_params.setdefault("distance_metric", "mips")
        self.dimensions = self.build_params.get("dimensions")
        self.pq_bytes = self.build_params.get("pq_bytes")
        if self.pq_bytes and not self.is_recompute:
            raise ValueError(
                "pq_bytes only speeds up recompute searches; build with is_recompute=True."
            )
        if self.pq_bytes and self.distance_metric.lower() == "l2":
            # The search normalizes the query before the PQ lookup, which keeps the inner
            # product's ranking but not the L2 distance's.
            raise ValueError("pq_bytes supports the mips and cosine metrics, not l2.")
        if not self.is_recompute and self.is_compact:
            # Auto-correct: non-recompute requires non-compact storage for HNSW
            logger.warning(
                "is_recompute=False requires non-compact HNSW. Forcing is_compact=False."
            )
            self.is_compact = False
            self.build_params["is_compact"] = False

    def build(self, data: np.ndarray, ids: list[str], index_path: str, **kwargs):
        from . import faiss  # type: ignore

        path = Path(index_path)
        index_dir = path.parent
        index_prefix = path.stem
        index_dir.mkdir(parents=True, exist_ok=True)
        # Side state left by updates describes the graph this build replaces.
        side_state_path(path).unlink(missing_ok=True)
        staged_side_state_path(path).unlink(missing_ok=True)
        rebuild_marker_path(path).unlink(missing_ok=True)

        if data.dtype != np.float32:
            logger.warning(f"Converting data to float32, shape: {data.shape}")
            data = data.astype(np.float32)

        metric_enum = get_metric_map().get(self.distance_metric.lower())
        if metric_enum is None:
            raise ValueError(f"Unsupported distance_metric '{self.distance_metric}'.")

        dim = self.dimensions or data.shape[1]
        index = faiss.IndexHNSWFlat(dim, self.M, metric_enum)
        index.hnsw.efConstruction = self.efConstruction

        if self.distance_metric.lower() == "cosine":
            data = normalize_l2(data)

        if self.pq_bytes is not None:
            # Before the graph, the slow step, so that a pq_bytes the data cannot take fails first.
            check_pq_bytes(int(self.pq_bytes), data.shape[1])
            if len(data) >= PQ_CENTROIDS:
                write_pq_files(data, index_dir, index_prefix, int(self.pq_bytes))
            else:
                # Not an error: updates can shrink any index, and `leann rebuild` must still build
                # it. The metadata keeps pq_bytes, so a rebuild with enough passages stores codes.
                for pq_file in pq_paths(index_dir, index_prefix):
                    pq_file.unlink(missing_ok=True)
                logger.warning(
                    "The graph is built without PQ codes: it has %d passages, and the codes need "
                    "at least %d. Searches with prune_ratio > 0 are refused until a rebuild with "
                    "that many.",
                    len(data),
                    PQ_CENTROIDS,
                )

        omp_threads = faiss.omp_get_max_threads()
        if self.num_threads:
            faiss.omp_set_num_threads(int(self.num_threads))
        try:
            index.add(data.shape[0], faiss.swig_ptr(data))
        finally:
            faiss.omp_set_num_threads(omp_threads)
        index_file = index_dir / f"{index_prefix}.index"
        faiss.write_index(index, str(index_file))

        # Persist ID map so searcher can map FAISS integer labels back to passage IDs
        try:
            idmap_file = index_dir / f"{index_prefix}.ids.txt"
            with open(idmap_file, "w", encoding="utf-8") as f:
                for id_str in ids:
                    f.write(str(id_str) + "\n")
        except Exception as e:
            logger.warning(f"Failed to write ID map: {e}")

        if self.is_compact:
            self._convert_to_csr(index_file)
        elif self.is_recompute:
            prune_hnsw_embeddings_inplace(str(index_file))

    def _convert_to_csr(self, index_file: Path):
        """Convert built index to CSR format"""
        mode_str = "CSR-pruned" if self.is_recompute else "CSR-standard"
        logger.info(f"INFO: Converting HNSW index to {mode_str} format...")

        csr_temp_file = index_file.with_suffix(".csr.tmp")

        success = convert_hnsw_graph_to_csr(
            str(index_file), str(csr_temp_file), prune_embeddings=self.is_recompute
        )

        if success:
            logger.info("✅ CSR conversion successful.")
            # index_file_old = index_file.with_suffix(".old")
            # shutil.move(str(index_file), str(index_file_old))
            shutil.move(str(csr_temp_file), str(index_file))
            logger.info(f"INFO: Replaced original index with {mode_str} version at '{index_file}'")
        else:
            # Clean up and fail fast
            if csr_temp_file.exists():
                os.remove(csr_temp_file)
            raise RuntimeError("CSR conversion failed - cannot proceed with compact format")


# A graph search visits about this many passages for each unit of its complexity.
VISITS_PER_COMPLEXITY = 15
# Passages per distance request, as many as a node of the default graph has neighbors, so that
# a slow model has as long for one reply as in a graph search.
DISTANCE_BATCH = 64


class HNSWSearcher(BaseSearcher):
    def __init__(self, index_path: str, **kwargs):
        super().__init__(
            index_path,
            backend_module_name="leann_backend_hnsw.hnsw_embedding_server",
            **kwargs,
        )
        from . import faiss  # type: ignore

        self.distance_metric = (
            self.meta.get("backend_kwargs", {}).get("distance_metric", "mips").lower()
        )
        metric_enum = get_metric_map().get(self.distance_metric)
        if metric_enum is None:
            raise ValueError(f"Unsupported distance_metric '{self.distance_metric}'.")

        backend_meta_kwargs = self.meta.get("backend_kwargs", {})
        self.is_compact = self.meta.get("is_compact", backend_meta_kwargs.get("is_compact", True))
        default_pruned = backend_meta_kwargs.get("is_recompute", self.is_compact)
        self.is_pruned = bool(self.meta.get("is_pruned", default_pruned))

        index_file = self.index_dir / f"{self.index_path.stem}.index"
        if not index_file.exists():
            raise FileNotFoundError(f"HNSW index file not found at {index_file}")
        if rebuild_marker_path(self.index_path).exists():
            raise RuntimeError(unfinished_update_message(self.index_path))

        hnsw_config = faiss.HNSWIndexConfig()
        hnsw_config.is_compact = self.is_compact
        hnsw_config.is_recompute = (
            self.is_pruned
        )  # In C++ code, it's called is_recompute, but it's only for loading IIUC.

        self._index = faiss.read_index(str(index_file), faiss.IO_FLAG_MMAP, hnsw_config)

        self._side = load_side_state(
            self.index_path, self._index.d, self.meta.get("side_state"), self._index.ntotal
        )
        self._live_bits: Optional[np.ndarray] = None
        if self._side.dead_labels.size:
            live = np.ones(self._index.ntotal, dtype=bool)
            live[self._side.dead_labels] = False
            self._live_bits = np.packbits(live, bitorder="little")

        # Why prune_ratio cannot be used on this index, or None when its PQ codes are loaded.
        self.pq_codes_problem: Optional[str] = (
            "prune_ratio requires an index built with --pq-bytes N, and this index was built "
            "without PQ codes"
        )
        self.pq_codes_remedy = PRUNE_REMEDY
        if backend_meta_kwargs.get("pq_bytes"):
            stem = self.index_path.stem
            ntotal = self._index.ntotal
            if ntotal - self._side.dead_labels.size + self._side.buffer_ids.size < PQ_CENTROIDS:
                self.pq_codes_remedy = TOO_FEW_PASSAGES_REMEDY
            problem = check_pq_codes(self.index_dir, stem, self.meta.get("pq_codes"), ntotal)
            if problem is None:
                pivots_file, codes_file, _ = pq_paths(self.index_dir, stem)
                if not self._index.hnsw.load_pq_pruning_data(str(pivots_file), str(codes_file)):
                    problem = (
                        f"faiss could not load the PQ codebook {pivots_file.name} of this index"
                    )
            self.pq_codes_problem = None
            if problem is not None:
                self.pq_codes_problem = (
                    f"prune_ratio requires PQ codes that match the index, and {problem}"
                )
                # The build or update that had too few passages for codes has warned about it.
                logger.log(
                    logging.INFO if ntotal < PQ_CENTROIDS else logging.WARNING,
                    "%s: %s; plain search works, and prune_ratio > 0 is refused. %s",
                    index_file,
                    problem,
                    self.pq_codes_remedy,
                )

        # Load ID map if available
        self._id_map: list[str] = []
        try:
            idmap_file = self.index_dir / f"{self.index_path.stem}.ids.txt"
            if idmap_file.exists():
                with open(idmap_file, encoding="utf-8") as f:
                    self._id_map = [line.rstrip("\n") for line in f]
        except Exception as e:
            logger.warning(f"Failed to load ID map: {e}")

    def search_among(
        self,
        query: np.ndarray,
        passage_ids: set[str],
        top_k: int,
        complexity: int = 64,
        zmq_port: Optional[int] = None,
    ) -> Optional[dict[str, Any]]:
        """Score every given passage, unless a graph search would visit fewer passages."""
        if len(passage_ids) > VISITS_PER_COMPLEXITY * complexity:
            return None
        if self.is_pruned and zmq_port is None:
            return None  # search() explains that this index needs recompute

        from . import faiss  # type: ignore

        ids = self._id_map or [str(label) for label in range(self._index.ntotal)]
        # An update may have added a passage under the ID of a removed one.
        dead = set(self._side.dead_labels.tolist())
        labels = [
            label
            for label, passage_id in enumerate(ids)
            if passage_id in passage_ids and label not in dead
        ]
        query = query.astype(np.float32)
        if self.distance_metric == "cosine":
            query = normalize_l2(query)

        # Lower is better here for every metric, as inside the graph search.
        def distances_to(vectors: np.ndarray) -> np.ndarray:
            if self.distance_metric == "l2":
                return np.square(vectors - query).sum(axis=1)
            return -(vectors @ query[0])

        if self.is_pruned:
            distances = np.empty(len(labels), dtype=np.float32)
            for start in range(0, len(labels), DISTANCE_BATCH):
                batch = labels[start : start + DISTANCE_BATCH]
                distances[start : start + len(batch)] = self._compute_embedding_via_server(
                    [batch, query[0].tolist()], zmq_port
                )[0]
        else:
            keys = np.array(labels, dtype=np.int64)
            vectors = np.empty((len(labels), self._index.d), dtype=np.float32)
            self._index.reconstruct_batch(
                len(labels), faiss.swig_ptr(keys), faiss.swig_ptr(vectors)
            )
            distances = distances_to(vectors)

        # Passages added since the graph was built have no label, but a vector in the side file.
        added = np.array([i in passage_ids for i in self._side.buffer_ids.tolist()], dtype=bool)
        names = [ids[label] for label in labels] + self._side.buffer_ids[added].tolist()
        distances = np.concatenate([distances, distances_to(self._side.buffer_vectors[added])])

        # The server answers 1e9 for a passage that it could not embed.
        usable = np.flatnonzero(np.isfinite(distances) & (distances != 1e9))
        if len(usable) < len(names):
            message = f"{len(names) - len(usable)} of {len(names)} passages have no embedding"
            if not len(usable):
                raise RuntimeError(f"Search failed: {message}. See the embedding server's log.")
            logger.warning(f"Left out of the results: {message}")

        best = usable[np.argsort(distances[usable], kind="stable")][:top_k]
        scores = distances[best] if self.distance_metric == "l2" else -distances[best]
        return {"labels": [[names[i] for i in best]], "distances": scores[None]}

    def search(
        self,
        query: np.ndarray,
        top_k: int,
        zmq_port: Optional[int] = None,
        complexity: int = 64,
        beam_width: int = 1,
        prune_ratio: float = 0.0,
        recompute_embeddings: bool = True,
        pruning_strategy: Literal["global", "local", "proportional"] = "global",
        batch_size: int = 0,
        **kwargs,
    ) -> dict[str, Any]:
        """
        Search for nearest neighbors using HNSW index.

        Args:
            query: Query vectors (B, D) where B is batch size, D is dimension
            top_k: Number of nearest neighbors to return
            complexity: Search complexity/efSearch, higher = more accurate but slower
            beam_width: Number of parallel search paths/beam_size
            prune_ratio: Ratio of neighbors to prune via PQ (0.0-1.0)
            recompute_embeddings: Whether to fetch fresh embeddings from server
            pruning_strategy: PQ candidate selection strategy:
                - "global": Use global PQ queue size for selection (default)
                - "local": Local pruning, sort and select best candidates
                - "proportional": Base selection on new neighbor count ratio
            zmq_port: ZMQ port for embedding server communication. Must be provided if recompute_embeddings is True.
            batch_size: Neighbor processing batch size, 0=disabled (HNSW-specific)
            **kwargs: Additional HNSW-specific parameters (for legacy compatibility)

        Returns:
            Dict with 'labels' (list of lists) and 'distances' (ndarray)
        """
        from . import faiss  # type: ignore

        if prune_ratio > 0 and self.pq_codes_problem is not None:
            raise ValueError(f"{self.pq_codes_problem}. {self.pq_codes_remedy}")
        if not recompute_embeddings and self.is_pruned:
            raise RuntimeError(
                "Recompute is required for pruned/compact HNSW index. "
                "Re-run search with --recompute, or rebuild with --no-recompute and --no-compact."
            )
        if recompute_embeddings:
            if zmq_port is None:
                raise ValueError("zmq_port must be provided if recompute_embeddings is True")
            if hasattr(self._index, "set_zmq_port"):
                self._index.set_zmq_port(zmq_port)

        if query.dtype != np.float32:
            query = query.astype(np.float32)
        if self.distance_metric == "cosine":
            query = normalize_l2(query)

        params = faiss.SearchParametersHNSW()
        if zmq_port is not None:
            params.zmq_port = zmq_port  # C++ code won't use this if recompute_embeddings is False
        params.efSearch = complexity
        params.beam_size = beam_width

        # For OpenAI embeddings with cosine distance, disable relative distance check
        # This prevents early termination when all scores are in a narrow range
        embedding_model = self.meta.get("embedding_model", "").lower()
        if self.distance_metric == "cosine" and any(
            openai_model in embedding_model for openai_model in ["text-embedding", "openai"]
        ):
            params.check_relative_distance = False
        else:
            params.check_relative_distance = True

        # PQ pruning: direct mapping to HNSW's pq_pruning_ratio
        params.pq_pruning_ratio = prune_ratio

        # Map pruning_strategy to HNSW parameters
        if pruning_strategy == "local":
            params.local_prune = True
            params.send_neigh_times_ratio = 0.0
        elif pruning_strategy == "proportional":
            params.local_prune = False
            params.send_neigh_times_ratio = 1.0  # Any value > 1e-6 triggers proportional mode
        else:  # "global"
            params.local_prune = False
            params.send_neigh_times_ratio = 0.0

        # HNSW-specific batch processing parameter
        params.batch_size = batch_size

        if self._live_bits is not None:
            # Removed passages still route the search but never enter its results.
            live_selector = faiss.IDSelectorBitmap(
                self._live_bits.size, faiss.swig_ptr(self._live_bits)
            )
            params.sel = live_selector

        batch_size_query = query.shape[0]
        distances = np.empty((batch_size_query, top_k), dtype=np.float32)
        labels = np.empty((batch_size_query, top_k), dtype=np.int64)

        search_time = time.time()
        self._index.search(
            query.shape[0],
            faiss.swig_ptr(query),
            top_k,
            faiss.swig_ptr(distances),
            faiss.swig_ptr(labels),
            params,
        )
        search_time = time.time() - search_time
        logger.info(f"  Search time in HNSWSearcher.search() backend: {search_time} seconds")
        if self._id_map:

            def map_label(x: int) -> str:
                if 0 <= x < len(self._id_map):
                    return self._id_map[x]
                return str(x)

            string_labels = [
                [map_label(int(label)) for label in batch_labels] for batch_labels in labels
            ]
        else:
            string_labels = [
                [str(int_label) for int_label in batch_labels] for batch_labels in labels
            ]

        if self._side.buffer_ids.size:
            string_labels, distances = self._merge_buffer(
                query, labels, string_labels, distances, top_k
            )

        return {"labels": string_labels, "distances": distances}

    def _merge_buffer(
        self,
        query: np.ndarray,
        labels: np.ndarray,
        string_labels: list[list[str]],
        distances: np.ndarray,
        top_k: int,
    ) -> tuple[list[list[str]], np.ndarray]:
        """Merge the passages added since the graph was built into the graph's results.

        They are scored exactly, with the score the graph search returns: the inner product for
        mips and cosine (both sides normalized for cosine), the squared distance for l2.
        """
        vectors = self._side.buffer_vectors
        if self.distance_metric == "l2":
            scores = (
                np.square(query).sum(axis=1, keepdims=True)
                - 2 * query @ vectors.T
                + np.square(vectors).sum(axis=1)
            )
            keys = np.concatenate([np.where(labels < 0, np.inf, distances), scores], axis=1)
        else:
            scores = query @ vectors.T
            keys = -np.concatenate([np.where(labels < 0, -np.inf, distances), scores], axis=1)
        order = np.argsort(keys, axis=1, kind="stable")[:, :top_k]
        merged = np.take_along_axis(np.concatenate([distances, scores], axis=1), order, axis=1)
        buffer_ids = self._side.buffer_ids.tolist()
        merged_labels = []
        for row, picks in zip(string_labels, order.tolist()):
            candidates = row + buffer_ids
            merged_labels.append([candidates[j] for j in picks])
        return merged_labels, merged.astype(np.float32)
