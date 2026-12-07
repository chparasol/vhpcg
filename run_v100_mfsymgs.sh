#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${ROOT_DIR}/matrix_free_spmv_symgs_fusion"
RESULTS_DIR="${ROOT_DIR}/results"

SIZE="${1:-256}"
RT="${2:-30}"
GSS="${3:-4096}"

MPI_EXTRA="${MPI_EXTRA:---oversubscribe --mca pml ^ucx --mca btl ^openib,smcuda -mca coll_hcoll_enable 0 -x coll_hcoll_np=0 --bind-to none}"

detect_cuda() {
  if [[ -n "${CUDA_PATH:-}" && -x "${CUDA_PATH}/bin/nvcc" ]]; then
    return
  fi
  if command -v nvcc >/dev/null 2>&1; then
    CUDA_PATH="$(cd "$(dirname "$(command -v nvcc)")/.." && pwd)"
  else
    CUDA_PATH="/usr/local/cuda"
  fi
  export CUDA_PATH
}

detect_mpi() {
  if [[ -n "${MPI_PATH:-}" && -x "${MPI_PATH}/bin/mpirun" ]]; then
    return
  fi
  if command -v mpirun >/dev/null 2>&1; then
    MPI_PATH="$(cd "$(dirname "$(command -v mpirun)")/.." && pwd)"
  else
    MPI_PATH="/usr"
  fi
  export MPI_PATH
}

set_default_paths() {
  detect_cuda
  detect_mpi
  export MATHLIBS_PATH="${MATHLIBS_PATH:-${CUDA_PATH}}"
  export NCCL_PATH="${NCCL_PATH:-/usr}"
  export NVPL_SPARSE_PATH="${NVPL_SPARSE_PATH:-${CUDA_PATH}}"
  export NVPL_SPARSE="${NVPL_SPARSE:-${NVPL_SPARSE_PATH}}"
  export PATH="${CUDA_PATH}/bin:${MPI_PATH}/bin:${PATH}"
  export LD_LIBRARY_PATH="${CUDA_PATH}/lib64:${NCCL_PATH}/lib:${NVPL_SPARSE_PATH}/lib:${LD_LIBRARY_PATH:-}"
}

set_case_env() {
  export HPCG_USE_MATRIX_FREE_SPMV=1
  export HPCG_USE_MATRIX_FREE_SYMGS=1
  export HPCG_USE_COARSENED_SPMV=0
  export HPCG_USE_CPU_COARSE_SYMGS=0
  export HPCG_EXPERIMENTAL_MULTIRANK_MF_SPMV=0
  export HPCG_EXPERIMENTAL_MULTIRANK_MF_SYMGS=0
}

usage() {
  cat <<'EOF'
Usage:
  bash run_v100_mfsymgs.sh [size] [rt] [gss]

Examples:
  bash run_v100_mfsymgs.sh 128 10 4096
  bash run_v100_mfsymgs.sh 256 30 4096
  bash run_v100_mfsymgs.sh 256 300 4096

This package runs the V100 single-GPU stage:
  Matrix-Free SpMV + matrix-free color-range SYMGS + Fusion

Expected previous result:
  256^3 short run: about 249.9 GFLOP/s VALID
  256^3 rt=300: 249.721 GFLOP/s VALID
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

set_default_paths
set_case_env
mkdir -p "$RESULTS_DIR"

echo "========== build matrix-free SpMV + SYMGS + fusion =========="
(
  cd "$SRC_DIR"
  bash ./build_sample.sh 0 local 3 1 1 0 1 0
)

OUTDIR="${RESULTS_DIR}/mfsymgs_${SIZE}_${RT}s_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTDIR"
LOGFILE="${OUTDIR}/run.log"

{
  echo "case=matrix_free_spmv_symgs_fusion"
  echo "date=$(date -Is)"
  echo "SIZE=${SIZE} RT=${RT} GSS=${GSS}"
  echo "CUDA_PATH=${CUDA_PATH}"
  echo "MPI_PATH=${MPI_PATH}"
  echo "MATHLIBS_PATH=${MATHLIBS_PATH}"
  echo "NCCL_PATH=${NCCL_PATH}"
  echo "HPCG_USE_MATRIX_FREE_SPMV=${HPCG_USE_MATRIX_FREE_SPMV}"
  echo "HPCG_USE_MATRIX_FREE_SYMGS=${HPCG_USE_MATRIX_FREE_SYMGS}"
  echo "HPCG_USE_COARSENED_SPMV=${HPCG_USE_COARSENED_SPMV}"
  nvidia-smi || true
  nvcc --version || true
} > "${OUTDIR}/env.txt" 2>&1

echo "========== run ${SIZE}^3 rt=${RT} gss=${GSS} =========="
(
  cd "$SRC_DIR"
  mpirun ${MPI_EXTRA} -np 1 ./bin/hpcg.sh --exec-name ./bin/xhpcg \
    --nx "${SIZE}" --ny "${SIZE}" --nz "${SIZE}" --rt "${RT}" --b 0 --gss "${GSS}"
) 2>&1 | tee "$LOGFILE"

grep -E "GFLOP/s|Final Summary|VALID|PASSED|FAILED|HPCG result|Total with convergence" "$LOGFILE" > "${OUTDIR}/summary_extract.txt" || true

echo "Result directory: ${OUTDIR}"
echo "Done."
