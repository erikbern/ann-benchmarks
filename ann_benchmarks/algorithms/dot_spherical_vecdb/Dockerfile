FROM ann-benchmarks

RUN git clone --depth 1 --branch v2.3.1 https://github.com/Nondual-Observer/dot-spherical-vecdb.git /tmp/dot-spherical-vecdb && \
    cd /tmp/dot-spherical-vecdb && \
    make clean && \
    (make BASE_FLAGS="-std=c++17 -Wall -Wextra -Iinclude -pthread" || make portable BASE_FLAGS="-std=c++17 -Iinclude -pthread") && \
    SITE_DIR="$(python3 -c 'import pathlib, numpy; print(pathlib.Path(numpy.__file__).resolve().parents[1])')" && \
    cp spherical_index.py paley_core.py libsph_vecdb_neon.so "$SITE_DIR/" && \
    cd /home/app && rm -rf /tmp/dot-spherical-vecdb

RUN python3 -c "import spherical_index as si; print('DOT Spherical VecDB v2.3.1 ready:', si.LIB_PATH, si.SphericalHNSWIndex, si.SphericalIVFIndex)"
