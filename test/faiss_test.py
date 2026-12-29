import numpy as np
import pytest


@pytest.mark.parametrize("count", [2, 3])
def test_faiss_query_omits_missing_neighbors(count):
    faiss = pytest.importorskip("faiss")
    from ann_benchmarks.algorithms.faiss.module import FaissIVF

    # Only the first vector lies in the probed list, even though the index
    # contains more than count vectors. Faiss pads missing labels with -1.
    quantizer = faiss.IndexFlatL2(1)
    quantizer.add(np.array([[0], [10]], dtype=np.float32))
    algo = FaissIVF("euclidean", 2)
    algo.index = faiss.IndexIVFFlat(quantizer, 1, 2)
    algo.index.add(np.array([[0], [8], [9], [10]], dtype=np.float32))
    algo.index.nprobe = 1

    query = np.array([[0]], dtype=np.float32)
    algo.batch_query(query, count)
    assert algo.get_batch_results() == [[0]]
    assert list(algo.query(query[0], count)) == [0]

    algo.index.nprobe = 2
    assert list(algo.query(query[0], count)) == list(range(count))
