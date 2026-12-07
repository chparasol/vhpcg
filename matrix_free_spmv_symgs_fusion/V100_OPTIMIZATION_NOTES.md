# V100 Matrix-Free Optimization Notes

This package adds single-GPU matrix-free kernels on top of NVIDIA HPCG.  The
goal is to exploit the regular 3D 27-point stencil structure of HPCG instead of
always using the generic cuSPARSE SELL/SpSV path.

## What Changed

1. `setup/Make.CUDA_X86`
   - Adds `sm_70` to the default CUDA architecture list for Tesla V100.
   - Uses `CUDA_ARCH ?=` so the architecture can still be overridden.

2. `src/ComputeSPMV.cpp`, `src/CudaKernels.cu`, `src/CudaKernels.hpp`
   - Adds a single-rank matrix-free 27-point stencil SpMV.
   - The kernel works in NVIDIA HPCG's optimized/permuted vector order by using
     `opt2ref` and `ref2opt`.
   - The main path is split into:
     - an interior kernel without boundary checks,
     - a boundary kernel for faces/edges/corners.
   - It is enabled only when there is no halo data:
     `A.geom->size == 1`, `A.totalToBeSent == 0`, and `A.extNnz == 0`.
   - Multi-GPU runs automatically fall back to the original cuSPARSE path.
   - Adds a fused single-GPU matrix-free `SpMV + dot(x, Ax)` path used by CG
     for `pAp`, reducing one vector read and one separate cuBLAS dot call.

3. `src/ComputeSYMGS.cpp`, `src/CudaKernels.cu`, `src/CudaKernels.hpp`
   - Adds an experimental matrix-free color-range symmetric Gauss-Seidel smoother.
   - It uses NVIDIA HPCG's existing coloring/permutation output:
     `opt2ref` is sorted by color and `gpuAux.colorCountCpu[color]` gives each
     color's contiguous row range.
   - Unlike the first prototype, each color kernel launches only the rows of
     that color instead of scanning the whole matrix.
   - For `step == 1`, the output vector is explicitly zeroed before the forward
     sweep. This matches the original lower-solve semantics and avoids using
     stale vector contents from previous CG/MG calls.
   - This is off by default because it changes the MG/SYMGS core path and must
     be validated on the server.
   - Enable it with `HPCG_USE_MATRIX_FREE_SYMGS=1`.

4. `src/CG.cpp`, `src/CudaKernels.cu`, `src/CudaKernels.hpp`
   - Adds `UpdateXRCuda`, a fused CUDA kernel for:
     - `x = x + alpha * p`
     - `r = r - alpha * Ap`
   - Adds a single-GPU matrix-free fused `UpdateXR + dot(r, r)` path.

5. `src/CudaKernels.cu`
   - Removes the forced `cudaStreamSynchronize(stream)` from `ComputeWAXPBYCuda`.
   - This reduces unnecessary host blocking, but changes WAXPBY timing
     attribution.

6. `src/main.cpp`
   - Makes `--mr=` control `Use_Hpcg_Mem_Reduction`.
   - Enables matrix-free SpMV after the optimized vector permutation phase.

7. `setup/Make.CUDA_X86` and `bin/hpcg.dat`
   - Links `-lmpi_cxx` for OpenMPI installations that still require the C++ MPI
     compatibility library.
   - Adds `bin/hpcg.dat` so the configure script can copy the expected default
     input file.

## Runtime Switches

Matrix-free SpMV is enabled by default for single-rank GPU runs:

```bash
HPCG_USE_MATRIX_FREE_SPMV=1
```

Disable it without recompiling:

```bash
HPCG_USE_MATRIX_FREE_SPMV=0
```

Experimental color-range matrix-free SYMGS is disabled by default. Enable it
only after the SpMV-only version is confirmed `VALID`:

```bash
HPCG_USE_MATRIX_FREE_SYMGS=1
```

## Build on V100

From the project root:

```bash
mkdir -p build
cp -r src setup Makefile build/
cd build

make -j 8 arch=CUDA_X86 \
  USE_CUDA=1 USE_GRACE=0 USE_NCCL=1 \
  MPdir=/usr/lib/x86_64-linux-gnu/openmpi \
  MPlib=/usr/lib/x86_64-linux-gnu/openmpi/lib \
  Mathdir=/usr/local/cuda \
  NCCLdir=/usr/local/cuda \
  CUDA_HOME=/usr/local/cuda \
  NVPL_PATH=/tmp \
  HPCG_VER_MAJOR=3 HPCG_VER_MINOR=1 \
  HPCG_COMMIT_HASH=matrix-free-v100 \
  CUDA_ARCH="-gencode=arch=compute_70,code=sm_70"
```

If NCCL is not available, build with `USE_NCCL=0` and omit `NCCLdir`.

## Recommended Test Order

### 1. NVIDIA-compatible fallback

```bash
HPCG_USE_MATRIX_FREE_SPMV=0 CUDA_VISIBLE_DEVICES=0 \
mpirun --allow-run-as-root -np 1 \
  ./bin/xhpcg --nx=128 --ny=128 --nz=128 --rt=10 --b=1 --gss=256 --mr=1
```

### 2. Matrix-free SpMV only

```bash
HPCG_USE_MATRIX_FREE_SPMV=1 CUDA_VISIBLE_DEVICES=0 \
mpirun --allow-run-as-root -np 1 \
  ./bin/xhpcg --nx=128 --ny=128 --nz=128 --rt=10 --b=1 --gss=256 --mr=1
```

### 3. Matrix-free SpMV + experimental 8-color SYMGS

```bash
HPCG_USE_MATRIX_FREE_SPMV=1 HPCG_USE_MATRIX_FREE_SYMGS=1 CUDA_VISIBLE_DEVICES=0 \
mpirun --allow-run-as-root -np 1 \
  ./bin/xhpcg --nx=128 --ny=128 --nz=128 --rt=10 --b=1 --gss=256 --mr=1
```

Only move to `256^3` / longer `--rt` after each small test reports `VALID`.

If SYMGS still reports `INVALID`, keep `HPCG_USE_MATRIX_FREE_SYMGS=0` and use
the SpMV/fused-operator path for the report; that path has already preserved
the NVIDIA MG/SYMGS semantics in server testing.

## Measurement Notes

- Judge performance by `Raw Total` and the final `VALID` HPCG rating.
- WAXPBY GFLOP/s may look artificially high because its stream synchronization
  was removed; do not claim WAXPBY itself became hundreds of times faster.
- Matrix-free SpMV affects only single-rank GPU runs in this package.
- Matrix-free SYMGS is experimental and intentionally controlled by an
  environment variable because it changes the preconditioner core.
- The SYMGS implementation is now color-range based, but CUDA Graph capture and
  further coarse-level kernel fusion are still future work.
- The fused `SpMV+pAp` and `UpdateXR+norm` paths are active only for single-rank
  matrix-free SpMV runs.
