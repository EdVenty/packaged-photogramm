# MVS worker: OpenMVS with CUDA, built the same way as upstream docker/buildInDocker.sh.
ARG CUDA_IMAGE=nvidia/cuda:12.4.1-devel-ubuntu22.04
FROM ${CUDA_IMAGE}

ARG OPENMVS_REPO=https://github.com/cdcseacave/openMVS.git
ARG OPENMVS_BRANCH=v2.4.0
ARG CGAL_VERSION=v6.0.1
ARG CUDA_ARCHITECTURES="75;80;86;89"
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -yq --no-install-recommends \
        build-essential git cmake ca-certificates python3 python3-dev \
        libpng-dev libjpeg-dev libtiff-dev libglu1-mesa-dev libglew-dev libglfw3-dev \
        libboost-iostreams-dev libboost-program-options-dev libboost-system-dev \
        libboost-exception-dev libboost-serialization-dev libboost-thread-dev libopencv-dev \
        libgmp-dev libmpfr-dev zlib1g-dev \
 && rm -rf /var/lib/apt/lists/*

# Eigen 3.4 (built against CUDA as upstream does)
RUN git clone --depth 1 --branch 3.4 https://gitlab.com/libeigen/eigen /src/eigen \
 && cmake -S /src/eigen -B /src/eigen_build -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda/ \
 && cmake --build /src/eigen_build --target install && rm -rf /src/eigen /src/eigen_build

# CGAL (header-only install)
RUN git clone --depth 1 --branch ${CGAL_VERSION} https://github.com/cgal/cgal /src/cgal \
 && cmake -S /src/cgal -B /src/cgal_build && cmake --build /src/cgal_build --target install \
 && rm -rf /src/cgal /src/cgal_build

# Use a fixed CMake version for the OpenMVS build.
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3-venv \
 && python3 -m venv /opt/cmake \
 && /opt/cmake/bin/python -m pip install --no-cache-dir cmake==3.31.6 \
 && rm -rf /var/lib/apt/lists/*
ENV PATH="/opt/cmake/bin:${PATH}"
RUN cmake --version

# OpenMVS requires the nanoflann CMake package and a recent header.
RUN git clone --depth 1 --branch v1.7.1 https://github.com/jlblancoc/nanoflann.git /src/nanoflann \
 && cmake -S /src/nanoflann -B /src/nanoflann_build -DNANOFLANN_BUILD_EXAMPLES=OFF -DNANOFLANN_BUILD_TESTS=OFF \
 && cmake --install /src/nanoflann_build \
 && rm -rf /src/nanoflann /src/nanoflann_build

# OpenMVS v2.4.0 finds the VCGLib headers through VCG_ROOT.
RUN git clone https://github.com/cdcseacave/VCG.git /src/vcglib \
 && git -C /src/vcglib checkout --detach 658ba36d0a5666650da6e066b4794efc5a463407

# Ubuntu 22.04 lacks libjxl and OpenCV's JPEG XL encoder flags.
RUN git clone --recurse-submodules --branch ${OPENMVS_BRANCH} ${OPENMVS_REPO} /src/openMVS \
 && if [ "${OPENMVS_BRANCH}" = v2.4.0 ]; then \
      sed -i 's/REQUIRED IMPORTED_TARGET/IMPORTED_TARGET/' /src/openMVS/libs/IO/CMakeLists.txt; \
      sed -i '/if (ext == "\.jxl") {/,/} else/d' /src/openMVS/libs/Common/Types.inl; \
    fi \
 && cmake -S /src/openMVS -B /src/openMVS_build -DCMAKE_BUILD_TYPE=Release \
        -DOpenMVS_USE_CUDA=ON -DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64/stubs/ \
        -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda/ -DCUDA_INCLUDE_DIRS=/usr/local/cuda/include/ \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}" \
        -DEIGEN3_INCLUDE_DIR=/usr/local/include/eigen3 -DVCG_ROOT=/src/vcglib \
 && cmake --build /src/openMVS_build -j"$(nproc)" && cmake --install /src/openMVS_build \
 && rm -rf /src/openMVS /src/openMVS_build /src/vcglib

COPY worker/pgworker /opt/pgworker/pgworker
ENV PATH="/usr/local/bin/OpenMVS:${PATH}" PYTHONPATH=/opt/pgworker PYTHONUNBUFFERED=1 \
    PG_WORKER_KINDS=mvs
CMD ["python3", "-m", "pgworker"]
