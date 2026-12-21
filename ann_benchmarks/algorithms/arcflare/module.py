import os
import numpy as np
import scipy.sparse

import arcflare
from ..base.module import BaseANN


def _to_csr_sets(X):
    """Convert dense/bool array, scipy.sparse matrix, or list of index sequences to (offsets, items)."""
    if isinstance(X, list):
        n = len(X)
        offsets = np.empty(n + 1, dtype=np.uint64)
        offsets[0] = 0
        parts = []
        cur = 0
        for i, row in enumerate(X):
            arr = np.unique(np.asarray(row, dtype=np.uint32))
            parts.append(arr)
            cur += len(arr)
            offsets[i + 1] = cur
        items = np.concatenate(parts) if parts else np.empty(0, dtype=np.uint32)
        return offsets, np.ascontiguousarray(items, dtype=np.uint32)

    if scipy.sparse.issparse(X):
        csr = X.tocsr()
        csr.sort_indices()
        return (
            np.ascontiguousarray(csr.indptr, dtype=np.uint64),
            np.ascontiguousarray(csr.indices, dtype=np.uint32),
        )

    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array for set data, got shape {arr.shape}")
    if arr.dtype == np.bool_:
        n = arr.shape[0]
        rows, cols = np.nonzero(arr)
        counts = np.bincount(rows, minlength=n)
        offsets = np.empty(n + 1, dtype=np.uint64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        return offsets, np.ascontiguousarray(cols, dtype=np.uint32)

    csr = scipy.sparse.csr_matrix(arr)
    csr.sort_indices()
    return (
        np.ascontiguousarray(csr.indptr, dtype=np.uint64),
        np.ascontiguousarray(csr.indices, dtype=np.uint32),
    )


def _to_jaccard_query(v):
    if isinstance(v, np.ndarray) and v.dtype == np.bool_:
        return np.flatnonzero(v).astype(np.int64)
    return np.unique(np.asarray(v, dtype=np.int64))


class ArcFlare(BaseANN):
    def __init__(self, metric, method_param):
        if metric not in ("euclidean", "angular", "dot", "jaccard"):
            raise NotImplementedError(f"ArcFlare does not support metric {metric}")
        self.metric = metric
        self.method_param = dict(method_param)
        self.index = None
        self._query_args = {}
        self._q = None
        self._n = 10
        self._out = None
        self._res = None
        self._batch_X = None
        self._batch_n = 10
        self._batch_results = None
        self.name = f"ArcFlare({self.method_param})"

    def fit(self, X):
        n_threads = int(self.method_param.get("n_threads", os.cpu_count() or 0))
        if self.metric == "jaccard":
            self._fit_jaccard(X, n_threads)
        else:
            self._fit_dense(X, n_threads)

    def _fit_jaccard(self, X, n_threads):
        offsets, items = _to_csr_sets(X)
        self.index = arcflare.SetIndex(
            R=int(self.method_param.get("R", 48)),
            nn_k=int(self.method_param.get("nn_k", 64)),
            alpha=float(self.method_param.get("alpha", 1.05)),
            sig_bits=int(self.method_param.get("sig_bits", 0)),
            n_landmark=int(self.method_param.get("n_landmark", 64)),
            seed=int(self.method_param.get("seed", 42)),
            nnd_iters=int(self.method_param.get("nnd_iters", 12)),
            nnd_delta=float(self.method_param.get("nnd_delta", 0.001)),
        )
        self.index.build(offsets, items, n_threads=n_threads)

    def _fit_dense(self, X, n_threads):
        X_f32 = np.ascontiguousarray(X, dtype=np.float32)
        dim = int(X_f32.shape[1])
        eff_threads = n_threads if n_threads > 0 else (os.cpu_count() or 1)
        build_threads = max(1, min(eff_threads, max(1, len(X_f32) // 256)))

        m = int(self.method_param.get("m", self.method_param.get("hnsw_m", 32)))
        ef_c = int(self.method_param.get("ef_construction", self.method_param.get("hnsw_ef_construction", 400)))
        quant = self.method_param.get("quantization")
        if quant is None:
            quant = "sq4u" if self.method_param.get("sq4u", True) else "perdim_sq8"

        raw_pca = self.method_param.get("pca_dim", -1)
        pca_dim = -1 if raw_pca == "auto" else int(raw_pca)

        reorder_mode = str(self.method_param.get("reorder_mode", self.method_param.get("reorder", "gorder")))
        reorder = reorder_mode.lower() != "none"

        adv = arcflare.AdvancedConfig(
            alpha=float(self.method_param.get("alpha", self.method_param.get("hnsw_alpha", 1.0))),
            m0=int(self.method_param.get("m0", self.method_param.get("hnsw_m0", 0))),
            upper_m=int(self.method_param.get("upper_m", self.method_param.get("hnsw_upper_m", 16))),
            keep_pruned=bool(self.method_param.get("keep_pruned", self.method_param.get("hnsw_keep_pruned", False))),
            pca_dim=pca_dim,
            reorder=reorder,
            reorder_mode=reorder_mode if reorder else "none",
            n_threads=build_threads,
            k_clusters=int(self.method_param.get("k_clusters", 32)),
            n_entry_points=int(self.method_param.get("n_entry_points", 8)),
            n_cluster_seeds=int(self.method_param.get("n_cluster_seeds", 32)),
        )
        self.index = arcflare.Index(
            dimension=dim,
            metric=self.metric,
            m=m,
            ef_construction=ef_c,
            quantization=quant,
            advanced=adv,
        )
        self.index.build(X_f32)

    def _build_search_config(self, k):
        qa = self._query_args
        return arcflare.SearchConfig(
            k=int(k),
            ef=int(qa.get("ef", 0)),
            n_threads=int(qa.get("n_threads", 0)),
            advanced=arcflare.AdvancedSearchConfig(
                rerank_n=int(qa.get("rerank_n", 0)),
                term_eps=float(qa.get("term_eps", -1.0)),
                hnsw_seed=bool(qa.get("hnsw_seed", True)),
                pf2hop=bool(qa.get("pf2hop", True)),
                n_probe=int(qa.get("n_probe", 1)),
                max_visits=int(qa.get("max_visits", 0)),
                rerank_factor=int(qa.get("rerank_factor", 0)),
                n_cluster_seeds=int(qa.get("n_cluster_seeds", 0)),
                presort_seed_mult=int(qa.get("presort_seed_mult", 0)),
                scan_reorder=int(qa.get("scan_reorder", -1)),
            ),
        )

    def set_query_arguments(self, query_args):
        if isinstance(query_args, dict):
            self._query_args = dict(query_args)
        else:
            self._query_args = {"ef": int(query_args)}
        self.name = f"ArcFlare({self.method_param}, {self._query_args})"
        if self.index is None:
            return
        if self.metric == "jaccard":
            self.index.set_query_params(
                ef=int(self._query_args.get("ef", 64)),
                rerank=int(self._query_args.get("rerank", 0)),
                n_entry=int(self._query_args.get("n_entry", 0)),
            )
            self.prepare_query = self._prepare_query_jaccard
            self.run_prepared_query = self.index.run_prepared_query
            self.get_prepared_query_results = self._get_prepared_jaccard
            self.prepare_batch_query = self._prepare_batch_jaccard
            self.run_batch_query = self.index.run_batch_query
            return

        self._n = 10
        self._batch_n = 10
        self.index.set_search_config(self._build_search_config(self._n))
        self.prepare_query = self._prepare_query_dense
        self.run_prepared_query = self.index.run_prepared_query
        self.get_prepared_query_results = self._get_prepared_dense
        self.prepare_batch_query = self._prepare_batch_dense
        self.run_batch_query = self.index.run_batch_query

    def _ensure_out_1d(self, n):
        if self._out is None or self._out.shape[0] != n:
            self._out = np.empty(n, dtype=np.int64)

    def _prepare_query_dense(self, v, n):
        n_int = int(n)
        if n_int != self._n:
            self._n = n_int
            self.index.set_search_config(self._build_search_config(n_int))
        self._ensure_out_1d(n_int)
        if isinstance(v, np.ndarray) and v.dtype == np.float32 and v.flags.c_contiguous:
            self._q = v
        else:
            self._q = np.ascontiguousarray(v, dtype=np.float32)
        self.index.prepare_query(self._q, self._out)

    def _get_prepared_dense(self):
        return self._out

    def _prepare_query_jaccard(self, v, n):
        n_int = int(n)
        self._n = n_int
        self._ensure_out_1d(n_int)
        self._q = _to_jaccard_query(v)
        self.index.prepare_query(self._q, self._out)

    def _get_prepared_jaccard(self):
        got = self.index.last_prepared_count()
        return self._out[:got]

    def _prepare_batch_dense(self, X, n):
        n_int = int(n)
        if n_int != self._batch_n:
            self._batch_n = n_int
            self.index.set_search_config(self._build_search_config(n_int))
        X_f32 = np.ascontiguousarray(X, dtype=np.float32)
        self._batch_X = X_f32
        nq = int(X_f32.shape[0])
        if self._batch_results is None or self._batch_results.shape != (nq, n_int):
            self._batch_results = np.empty((nq, n_int), dtype=np.int64)
        n_threads = int(self._query_args.get("n_threads", 0))
        self.index.prepare_batch_query(self._batch_X, self._batch_results, n_threads=n_threads)

    def _prepare_batch_jaccard(self, X, n):
        n_int = int(n)
        self._batch_n = n_int
        q_off, q_items = _to_csr_sets(X)
        self._batch_X = (q_off, q_items)
        nq = max(0, len(q_off) - 1)
        if self._batch_results is None or self._batch_results.shape != (nq, n_int):
            self._batch_results = np.empty((nq, n_int), dtype=np.int64)
        n_threads = int(self._query_args.get("n_threads", 0))
        self.index.prepare_batch_query(q_off, q_items, self._batch_results, n_threads=n_threads)

    # Fallback hooks when called before set_query_arguments()
    def prepare_query(self, v, n):
        self._n = int(n)
        if self.metric == "jaccard":
            self._q = _to_jaccard_query(v)
        else:
            self._q = np.ascontiguousarray(v, dtype=np.float32)

    def run_prepared_query(self):
        if self.metric == "jaccard":
            self._res = self.index.search(
                self._q,
                self._n,
                ef=int(self._query_args.get("ef", 64)),
                rerank=int(self._query_args.get("rerank", 0)),
                n_entry=int(self._query_args.get("n_entry", 0)),
            )
        else:
            self._res = self.index.search(self._q, config=self._build_search_config(self._n))

    def get_prepared_query_results(self):
        return self._res

    def query(self, v, n):
        if self.metric == "jaccard":
            return self.index.search(
                _to_jaccard_query(v),
                int(n),
                ef=int(self._query_args.get("ef", 64)),
                rerank=int(self._query_args.get("rerank", 0)),
                n_entry=int(self._query_args.get("n_entry", 0)),
            )
        q_f32 = v if (isinstance(v, np.ndarray) and v.dtype == np.float32 and v.flags.c_contiguous) else np.ascontiguousarray(v, dtype=np.float32)
        return self.index.search(q_f32, config=self._build_search_config(int(n)))

    def prepare_batch_query(self, X, n):
        self._batch_n = int(n)
        if self.metric == "jaccard":
            self._batch_X = _to_csr_sets(X)
        else:
            self._batch_X = np.ascontiguousarray(X, dtype=np.float32)

    def run_batch_query(self):
        n_threads = int(self._query_args.get("n_threads", 0))
        if self.metric == "jaccard":
            q_off, q_items = self._batch_X
            self._batch_results = self.index.search_batch(
                q_off,
                q_items,
                self._batch_n,
                ef=int(self._query_args.get("ef", 64)),
                rerank=int(self._query_args.get("rerank", 0)),
                n_entry=int(self._query_args.get("n_entry", 0)),
                n_threads=n_threads,
            )
            return
        self._batch_results = self.index.search_batch(
            self._batch_X,
            config=self._build_search_config(self._batch_n),
            n_threads=n_threads,
        )

    def batch_query(self, X, n):
        self.prepare_batch_query(X, n)
        self.run_batch_query()

    def get_batch_results(self):
        return self._batch_results

    def done(self):
        if self.index is not None and hasattr(self.index, "clear_prepared"):
            self.index.clear_prepared()
        self.prepare_query = ArcFlare.prepare_query.__get__(self, ArcFlare)
        self.run_prepared_query = ArcFlare.run_prepared_query.__get__(self, ArcFlare)
        self.get_prepared_query_results = ArcFlare.get_prepared_query_results.__get__(self, ArcFlare)
        self.prepare_batch_query = ArcFlare.prepare_batch_query.__get__(self, ArcFlare)
        self.run_batch_query = ArcFlare.run_batch_query.__get__(self, ArcFlare)
        self._q = None
        self._out = None
        self._res = None
        self._batch_X = None
        self._batch_results = None
        self.index = None
