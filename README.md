# Pairwise Euclidean distances for SNP genotype data on the GPU

CUDA implementations of the all-pairs Euclidean distance matrix for genomic (SNP) data, exploiting the fact that every entry is in `{0, 1, 2}`. Two approaches are built and compared against a cuBLAS baseline:

1. **Bit-encoded kernels** – genotypes packed into 2 bits, the matrix product replaced by `AND`/`OR` + `popcount`.
2. **Tensor Core kernels** – genotypes stored as `int8` / `int4` and multiplied with the WMMA API.

On an RTX 2080 Ti with `n = m = 8192`, the best Tensor Core kernel is **~2.5× faster than cuBLAS `SSYRK`** (21.9 ms vs 56.0 ms) and the best bit-encoded kernel also edges it out (50.3 ms). Every run is checked against the cuBLAS result (`‖D − D_cublas‖₂ = 0`).

![Best variants vs cuBLAS](figures/best_vs_cublas.png)

> Final project for *Programación Masivamente Paralela en Procesadores Gráficos* (GPGPU), Facultad de Ingeniería, Universidad de la República (Uruguay), 2026.

## Problem

Given `X ∈ {0,1,2}^{n×m}` (n individuals, m SNPs), compute `D_ij = ‖x_i − x_j‖₂`. Rewriting the squared distance as

```
D² = Ñ + Ñᵀ − 2·X·Xᵀ,     Ñ_ij = ‖x_i‖²
```

moves almost all the cost into the product `X·Xᵀ`, which is where the GPU work goes. Both implementations share the same three stages: **(1)** convert / encode `X`, **(2)** compute the row norms with a warp-shuffle based recursive reduction, **(3)** compute `X·Xᵀ` tile by tile and fuse the distance formula into the epilogue. `D` is symmetric, so tiles below the diagonal exit early and each computed tile is written to both `D_ij` and `D_ji`.

## Results

Mean time of 10 runs (ms) on an NVIDIA RTX 2080 Ti, `n = m = 8192`. The timed region covers encoding, norms and the distance matrix (CUDA events; host→device copy excluded). Raw numbers for all sizes (32 … 8192) are in [`results/timings.csv`](results/timings.csv).

| Implementation | Variant | Time (ms) | vs cuBLAS |
| --- | --- | ---: | ---: |
| cuBLAS `SSYRK` + epilogue kernel | baseline | 55.96 | 1.00× |
| Bits | V1 – `atomicOr` encoding | 395.63 | 0.14× |
| Bits | V4 – interleaved 2-bit, 64-bit words | 205.39 | 0.27× |
| Bits | V5 – + shared-memory padding | 52.32 | 1.07× |
| Bits | **V6 – + coalesced encoding** | **50.33** | **1.11×** |
| Tensor Cores | V1 – `int8` WMMA | 85.28 | 0.66× |
| Tensor Cores | V3 – `int4` WMMA, coalesced symmetric stores | 32.48 | 1.72× |
| Tensor Cores | **V4 – V3 with 40×40 tile** | **21.93** | **2.55×** |

For small inputs (`n ≤ 512`) the custom kernels run in ~0.1–0.5 ms against ~0.6–0.8 ms for cuBLAS, which is dominated by library call overhead.

<p>
  <img src="figures/bits_variants.png" width="49%" alt="Bit-encoded variants">
  <img src="figures/tensor_cores_variants.png" width="49%" alt="Tensor Core variants">
</p>

## Implementations

### Bit-encoded (`src/snp_bits.cu`)

Each genotype is two bits, low `L` and high `H`: `0=(0,0)`, `1=(1,0)`, `2=(0,1)`. Then

```
x_i · x_j = popcount(L_i & L_j) + 2·popcount((H_i & L_j) | (L_i & H_j)) + 4·popcount(H_i & H_j)
‖x_i‖²    = popcount(L_i & ~H_i) + 4·popcount(H_i & ~L_i)
```

so the product needs no multiplications at all.

| Variant | Idea |
| --- | --- |
| 1 | Separate low/high arrays (32-bit words), encoding with `atomicOr` |
| 2 | Same layout, one thread builds a whole word → no atomics |
| 3 | Low/high bits interleaved in one 32-bit word (16 SNPs/word): half the global/shared traffic |
| 4 | Interleaved 64-bit words (32 SNPs/word), `__popcll` |
| 5 | Padded shared-memory tile (`[32][33]`) to remove bank conflicts |
| 6 | Encoding stage reads global memory coalesced via a shared-memory tile |

### Tensor Cores (`src/snp_tensor_cores.cu`)

`X·Xᵀ` is computed with `nvcuda::wmma` – one warp per sub-tile, accumulation in K-tiles staged through shared memory.

| Variant | Idea |
| --- | --- |
| 1 | `int8` fragments (16×16×16), 32×32 output tile, 4 warps |
| 2 | `int4` fragments (8×8×32), 8 SNPs packed per 32-bit word, 16 warps |
| 3 | V2 + transposed tile staged in shared memory so both the `D_ij` and `D_ji` stores are coalesced |
| 4 / 5 / 6 | V3 with 40×40 / 24×24 / 16×16 output tiles (800 / 256 / 128 threads per block) |

### Baseline (`src/cublas_baseline.cu`)

`cublasSsyrk` (upper triangle) followed by a small kernel that turns `X·Xᵀ` into `D` and mirrors it. The same cuBLAS path is used inside both programs to verify results.

## Build and run

Requirements: CUDA toolkit with `nvcc` and cuBLAS, and a GPU with compute capability ≥ 7.5 (the `int4` WMMA path needs Turing or newer; results above are from an RTX 2080 Ti). Nsight Systems (`nsys`) is optional.

```bash
# arguments: M (SNPs)  N (individuals)  VARIANT  PERF  PRINT
./bin/snp_bits         8192 8192 6 1 0   # bit-encoded V6, 10 timed runs
./bin/snp_tensor_cores 8192 8192 4 1 0   # Tensor Core V4, 10 timed runs
./bin/cublas_baseline  8192 8192 1 0     # baseline: M N PERF PRINT

scripts/run.sh tensor_cores 8192 8192 4  # same, building on demand and profiling with nsys if present
```

* `PERF=1` runs 10 repetitions and prints mean / std; `PERF=0` runs once.
* `PRINT=1` dumps the input and distance matrices (only sensible for small sizes).
* `M` and `N` must be multiples of 32; the `int4` variants additionally require `M % 32 == 0`. Non-square inputs are supported.
* The input is a random `{0,1,2}` matrix generated inside each program; every run prints `‖D − D_cublas‖₂`, which must be `0`.

## Repository layout

```
src/        CUDA sources (bits, Tensor Cores, cuBLAS baseline)
scripts/    run helper, Slurm example, plotting, synthetic data generator
results/    timings.csv  (mean/std per implementation, variant and size)
figures/    plots generated from results/timings.csv
```

## Possible next steps

* Overlap part of the work on the CPU while the GPU computes (listed as future work in the report).
* Explore larger/other tile shapes for the bit-encoded kernels, as was done for the Tensor Core ones.
