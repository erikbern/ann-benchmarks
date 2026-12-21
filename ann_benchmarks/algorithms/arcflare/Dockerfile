FROM ann-benchmarks

ARG ARCFLARE_REF=d4fba14137b241e6deb42c27f408551f4b09a531

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    gnupg \
    && curl -fsSL https://apt.llvm.org/llvm-snapshot.gpg.key \
        | gpg --dearmor -o /usr/share/keyrings/llvm-archive-keyring.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/llvm-archive-keyring.gpg] https://apt.llvm.org/jammy/ llvm-toolchain-jammy-23 main" \
        > /etc/apt/sources.list.d/llvm-23.list \
    && apt-get update && apt-get install -y --no-install-recommends \
    cmake \
    ninja-build \
    clang-23 \
    lld-23 \
    libomp-23-dev \
    && echo "/usr/lib/llvm-23/lib" > /etc/ld.so.conf.d/llvm-23.conf \
    && ldconfig \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir "scikit-build-core>=1.2.0" "nanobind>=3.1.0"

RUN mkdir -p /tmp/ArcFlare \
    && git -C /tmp/ArcFlare init \
    && git -C /tmp/ArcFlare remote add origin https://github.com/vdaas/ArcFlare.git \
    && git -C /tmp/ArcFlare fetch --depth 1 origin "${ARCFLARE_REF}" \
    && git -C /tmp/ArcFlare checkout FETCH_HEAD \
    && CC=clang-23 CXX=clang++-23 LDFLAGS="-fuse-ld=lld-23" pip install --no-cache-dir --no-build-isolation /tmp/ArcFlare/sdks/python \
    && rm -rf /tmp/ArcFlare

RUN python3 -c "import arcflare; print(arcflare.__name__, arcflare.Index, arcflare.SetIndex)"
