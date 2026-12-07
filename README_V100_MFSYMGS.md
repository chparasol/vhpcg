# V100 Matrix-Free SpMV + SYMGS + Fusion package

This package replays the V100 single-GPU optimization stage:

```text
Matrix-Free SpMV + matrix-free color-range SYMGS + Fusion
```

Expected previous result from the report:

| Problem | Runtime | Expected Final HPCG |
|---|---:|---:|
| `256^3` | short run | about `249.9 GFLOP/s VALID` |
| `256^3` | `rt=300` | `249.721 GFLOP/s VALID` |

This is the stage where matrix-free color-range SYMGS is added on top of the matrix-free SpMV/fused-operator path.

## Contents

```text
matrix_free_spmv_symgs_fusion/  source tree
run_v100_mfsymgs.sh             build + run script
results/                        output logs
README_V100_MFSYMGS.md          this file
```

## Server quick start

```bash
tar -xzf v100_single_mfsymgs_package.tar.gz
cd v100_single_mfsymgs_package

# Fast smoke test.
bash run_v100_mfsymgs.sh 128 10 4096

# Main test for the 249.9 GFLOP/s stage.
bash run_v100_mfsymgs.sh 256 30 4096

# Optional long confirmation, closer to the final report number.
bash run_v100_mfsymgs.sh 256 300 4096
```

Results are written to:

```text
v100_single_mfsymgs_package/results/
```

Each run directory contains:

- `env.txt`
- `run.log`
- `summary_extract.txt`

## Environment variables

The runner auto-detects CUDA and MPI from `nvcc` and `mpirun`. If needed, set them manually:

```bash
export CUDA_PATH=/usr/local/cuda
export MPI_PATH=/usr/local/mpi
export MATHLIBS_PATH=/usr/local/cuda
export NCCL_PATH=/usr
export NVPL_SPARSE_PATH=/usr/local/cuda
```

If OpenMPI transport settings fail on the rented server, override:

```bash
export MPI_EXTRA="--oversubscribe --bind-to none --mca pml ^ucx --mca btl ^openib,smcuda -mca coll_hcoll_enable 0 -x coll_hcoll_np=0"
```

## Runtime switches forced by the runner

The runner forces the intended stage:

```bash
HPCG_USE_MATRIX_FREE_SPMV=1
HPCG_USE_MATRIX_FREE_SYMGS=1
```

It disables unrelated later experiments:

```bash
HPCG_USE_COARSENED_SPMV=0
HPCG_USE_CPU_COARSE_SYMGS=0
HPCG_EXPERIMENTAL_MULTIRANK_MF_SPMV=0
HPCG_EXPERIMENTAL_MULTIRANK_MF_SYMGS=0
```

## Instruction for server AI

Please execute the package completely:

1. Unpack `v100_single_mfsymgs_package.tar.gz`.
2. Run `bash run_v100_mfsymgs.sh 128 10 4096`.
3. If the smoke test builds and finishes, run `bash run_v100_mfsymgs.sh 256 30 4096`.
4. If time is enough, also run `bash run_v100_mfsymgs.sh 256 300 4096`.
5. Check `summary_extract.txt` and `run.log`.
6. The final result must be the HPCG Final rating and must be `VALID`; do not report Raw SpMV or Raw MG as the final score.
7. Package results:

```bash
tar -czf v100_single_mfsymgs_results.tar.gz v100_single_mfsymgs_package/results
sha256sum v100_single_mfsymgs_results.tar.gz
```

Report:

- GPU model and CUDA version
- size / rt / gss
- Final HPCG GFLOP/s
- Raw SpMV
- Raw MG
- VALID / FAILED status

## Interpretation

This stage should be much faster than the Matrix-Free SpMV-only stage because the main bottleneck moves from SpMV to MG/SYMGS. The expected jump is:

```text
Matrix-Free SpMV + Fusion: about 162.9 GFLOP/s
Matrix-Free SpMV + SYMGS + Fusion: about 249.9 GFLOP/s
```

The improvement comes mainly from matrix-free color-range SYMGS, not from additional SpMV changes.
