import os
import tempfile
import numpy as np
import hnsw_lite_lib as hl

from ..base.module import BaseANN


_METRIC_MAP = {
    "euclidean": hl.Metric.L2,
    "angular": hl.Metric.COSINE,
    "dot": hl.Metric.INNER_PRODUCT,
}
if hasattr(hl.Metric, "L1"):
    _METRIC_MAP["manhattan"] = hl.Metric.L1


class HnswLite(BaseANN):
    def __init__(self, metric, method_param):
        if metric not in _METRIC_MAP:
            raise ValueError(f"Unsupported metric for hnsw_lite: {metric}")
        self._metric_name = metric
        self._metric = _METRIC_MAP[metric]
        self._method_param = dict(method_param)
        self._ef = 64
        self._index = None
        self._mmap_path = None
        self.res = None

    def fit(self, X):
        X = np.ascontiguousarray(X, dtype=np.float32)
        n, dim = X.shape

        params = hl.HnswParams()
        params.M = int(self._method_param["M"])
        params.ef_construction = int(self._method_param["efConstruction"])

        if self._metric == hl.Metric.COSINE and hasattr(params.quantization, "originals"):
            params.quantization.originals = hl.OriginalsKind.NONE

        quant = self._method_param.get("quantization")
        if quant == "sq8":
            params.quantization.codec = hl.Codec.SQ8
            params.quantization.train_after = min(50000, n)
            params.quantization.rerank = bool(self._method_param.get("rerank", True))

        if self._method_param.get("colocate_links", False) and hasattr(params, "colocate_links"):
            params.colocate_links = True

        idx = hl.HnswIndex(dim, self._metric, params)
        ids = np.arange(n, dtype=np.uint64)
        idx.add(ids, X, threads=0)

        if self._method_param.get("mmap", False) and not quant and hasattr(idx, "save_mapped"):
            fd, path = tempfile.mkstemp(prefix="hnsw_lite_ann_", suffix=".hnswm")
            os.close(fd)
            idx.save_mapped(path)
            del idx
            self._mmap_path = path
            self._index = hl.HnswIndex.open_mmap(path, verify_checksum=False)
        else:
            self._index = idx

    def set_query_arguments(self, ef):
        self._ef = int(ef)
        self.name = f"hnsw_lite({self._method_param}, ef={self._ef})"

    def query(self, v, n):
        q = np.ascontiguousarray(v, dtype=np.float32)
        ids, _ = self._index.search(q, k=n, ef=self._ef)
        return ids

    def batch_query(self, X, n):
        Q = np.ascontiguousarray(X, dtype=np.float32)
        ids, _ = self._index.search_batch(Q, k=n, ef=self._ef, threads=0)
        self.res = ids

    def get_batch_results(self):
        return self.res

    def done(self):
        self._index = None
        if self._mmap_path and os.path.exists(self._mmap_path):
            try:
                os.unlink(self._mmap_path)
            except OSError:
                pass
            self._mmap_path = None

    def freeIndex(self):
        self.done()
