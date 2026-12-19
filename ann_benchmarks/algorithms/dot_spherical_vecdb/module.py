"""erikbern/ann-benchmarks adapter for DOT Spherical VecDB v2.4.0 (HNSW-Paley4 & IVF-Paley4)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np

from ..base.module import BaseANN

_HOME_REPO = Path("/home/app/dot-spherical-vecdb")
if (_HOME_REPO / "spherical_index.py").exists() and str(_HOME_REPO) not in sys.path:
    sys.path.insert(0, str(_HOME_REPO))

from spherical_index import SphericalHNSWIndex, SphericalIVFIndex  # noqa: E402


def _available_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        try:
            return max(1, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    return max(1, os.cpu_count() or 1)


class DotSphericalVecDB(BaseANN):
    """Pure-CPU C++17 spherical quantizer and compressed-domain ANN engine (Paley-II 4-bit + E8-240).

    Supports both single-query `query(v, n)` (strictly 1-thread per ann-benchmarks rules)
    and multi-threaded `--batch` `batch_query(X, n)` / `get_batch_results()`.
    Zero padding on all dimensions divisible by 32 (128, 256, 384, 512, 768, 960, 1536, 2560, 3072).
    """

    def __init__(self, metric: str, method_param: Dict[str, Any]) -> None:
        if metric in ("angular", "cosine", "normalized"):
            self._metric = "cosine"
        elif metric in ("ip", "dot", "mips"):
            self._metric = "mips"
        else:
            raise NotImplementedError(f"DOT Spherical VecDB supports angular/cosine and ip/mips, got {metric!r}")

        self.mode = str(method_param.get("mode", "hnsw")).lower()
        self.M = int(method_param.get("M", 16))
        self.ef_construction = int(method_param.get("ef_construction", 128))
        self.nlist = int(method_param.get("nlist", 512))
        self.use_apl = bool(method_param.get("use_apl", True))
        self.e8_residual = bool(method_param.get("e8_residual", False))
        self.fp16_rerank = bool(method_param.get("fp16_rerank", False))
        self.prefilter_1bit_m = int(method_param.get("prefilter_1bit_m", 0))
        self.rerank_k = int(method_param.get("rerank_k", 0))
        self.n_threads = int(method_param.get("n_threads", _available_cpus()))

        self._raw_dim = 0
        self._eff_dim = 0
        self._query_param = 64
        self._index: Any = None
        self._prep_buf: Any = None
        self._batch_res: np.ndarray = np.empty((0, 0), dtype=np.int64)
        self._batch_sc: np.ndarray = np.empty((0, 0), dtype=np.float32)

    def fit(self, X: np.ndarray) -> None:
        Xf = np.ascontiguousarray(X, dtype=np.float32)
        if Xf.ndim != 2 or Xf.shape[0] == 0 or Xf.shape[1] <= 0:
            raise ValueError(f"Expected non-empty 2D array in fit(), got shape {Xf.shape}")
        self._raw_dim = int(Xf.shape[1])

        if self.mode == "hnsw":
            self._index = SphericalHNSWIndex(
                dim=self._raw_dim,
                M=self.M,
                ef_construction=self.ef_construction,
                metric=self._metric,
                use_apl=self.use_apl,
                build_e8_residual=self.e8_residual,
                build_fp16_rerank=self.fp16_rerank,
            )
            self._index.add(Xf, n_threads=self.n_threads)
        elif self.mode == "ivf":
            c_eff = min(self.nlist, max(1, Xf.shape[0] // 16))
            self._index = SphericalIVFIndex(
                dim=self._raw_dim,
                nlist=c_eff,
                metric=self._metric,
                use_apl=self.use_apl,
                build_1bit=(self.prefilter_1bit_m > 0),
                build_e8_residual=self.e8_residual,
                build_fp16_rerank=self.fp16_rerank,
            )
            self._index.add(Xf, n_threads=self.n_threads)
        else:
            raise ValueError(f"Unknown mode={self.mode!r}; expected 'hnsw' or 'ivf'")
        self._eff_dim = int(self._index.eff_dim)
        self._prep_buf = self._index.new_prepared_buffer(top_k=100)

    def set_query_arguments(self, query_param: Any, rerank_k: Optional[int] = None) -> None:
        if isinstance(query_param, (tuple, list)):
            self._query_param = int(query_param[0])
            if len(query_param) >= 2:
                self.rerank_k = int(query_param[1])
        else:
            self._query_param = int(query_param)
            if rerank_k is not None:
                self.rerank_k = int(rerank_k)

    def _effective_rerank_k(self, k: int) -> int:
        if not (self.e8_residual or self.fp16_rerank):
            return 0
        rr = max(self.rerank_k, int(k))
        if self.mode == "hnsw":
            return min(rr, max(self._query_param, int(k)))
        return rr

    def query(self, v: np.ndarray, n: int) -> np.ndarray:
        if self._index is None:
            raise RuntimeError("DotSphericalVecDB.query() called before fit()")
        kk = max(1, int(n))
        if self._prep_buf is None:
            self._prep_buf = self._index.new_prepared_buffer(top_k=kk)
        self._prep_buf.stage_raw(v, raw_dim=self._raw_dim)
        rr = self._effective_rerank_k(kk)
        if self.mode == "hnsw":
            nres = self._index.run_prepared_query(
                self._prep_buf,
                top_k=kk,
                ef_search=max(self._query_param, kk),
                rerank_k=rr,
            )
        else:
            nres = self._index.run_prepared_query(
                self._prep_buf,
                top_k=kk,
                nprobe=self._query_param,
                prefilter_1bit_m=self.prefilter_1bit_m,
                rerank_k=rr,
                n_threads=1,
            )
        ids = self._prep_buf.ids_view(nres)
        sc = self._prep_buf.out_sc[:nres]
        return ids[np.isfinite(sc)].copy()

    def batch_query(self, X: np.ndarray, n: int) -> None:
        if self._index is None:
            raise RuntimeError("DotSphericalVecDB.batch_query() called before fit()")
        kk = max(1, int(n))
        Qp = np.ascontiguousarray(X, dtype=np.float32)
        rr = self._effective_rerank_k(kk)
        if self.mode == "hnsw":
            self._batch_res, self._batch_sc = self._index.search_batch(
                Qp,
                top_k=kk,
                ef_search=max(self._query_param, kk),
                rerank_k=rr,
                n_threads=self.n_threads,
            )
        else:
            self._batch_res, self._batch_sc = self._index.search_batch(
                Qp,
                top_k=kk,
                nprobe=self._query_param,
                prefilter_1bit_m=self.prefilter_1bit_m,
                rerank_k=rr,
                n_threads=self.n_threads,
            )

    def get_batch_results(self) -> Iterable[np.ndarray]:
        return [self._batch_res[i][np.isfinite(self._batch_sc[i])] for i in range(len(self._batch_res))]

    def get_index_ram_bytes(self) -> int:
        return int(self._index.ram_bytes) if self._index is not None else 0

    def get_additional(self) -> Dict[str, Any]:
        return {"index_ram_bytes": self.get_index_ram_bytes(), "padded_dim": int(self._eff_dim)}

    def done(self) -> None:
        self._prep_buf = None
        self._index = None
        self._batch_res = np.empty((0, 0), dtype=np.int64)
        self._batch_sc = np.empty((0, 0), dtype=np.float32)

    def __str__(self) -> str:
        tag = (
            f"M={self.M},efc={self.ef_construction},ef={self._query_param}"
            if self.mode == "hnsw"
            else f"C={self.nlist},nprobe={self._query_param}"
        )
        extra = "+E8" if self.e8_residual else ("+FP16" if self.fp16_rerank else "")
        rk_val = self._effective_rerank_k(1) if (self.e8_residual or self.fp16_rerank) else 0
        rk = f",rk={rk_val}" if (self.e8_residual or self.fp16_rerank) else ""
        return f"DotSphericalVecDB({self.mode}{extra},{tag}{rk})"
