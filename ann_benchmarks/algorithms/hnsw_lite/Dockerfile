FROM ann-benchmarks

RUN pip install --no-cache-dir "hnsw-lite-lib>=0.4.0"

RUN python3 -c "import hnsw_lite_lib as hl; print('hnsw_lite_lib', hl.__version__)"
