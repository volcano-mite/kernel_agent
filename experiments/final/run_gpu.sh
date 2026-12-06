#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export CUDA_VISIBLE_DEVICES=GPU-3eb6dcde-39d1-984f-af3a-9722a0634976
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$PWD/.venv/bin:$CUDA_HOME/bin:$PATH"
if [[ -x /opt/rh/gcc-toolset-14/root/usr/bin/g++ ]]; then
    export CC=/opt/rh/gcc-toolset-14/root/usr/bin/gcc
    export CXX=/opt/rh/gcc-toolset-14/root/usr/bin/g++
fi
export FIB_DATASET_PATH="$PWD/.data/flashinfer-trace-rmsnorm"
export FIB_CACHE_PATH="$PWD/.cache/flashinfer-bench"
export FLASHINFER_WORKSPACE_BASE="$PWD"
exec .venv/bin/python -m experiments.final.run "$@"
