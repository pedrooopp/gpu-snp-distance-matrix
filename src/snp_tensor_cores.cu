#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <mma.h>
#include "cuda.h"
#include <cublas_v2.h>

using namespace nvcuda;

#define NUM_RUNS 10
#define BLOCK_SIZE_2D 32 // (debe ser divisible por 32)
#define WARP_SIZE 32
#define BLOCK_SIZE_1D 256 // Tamaño bloque para calculo de norma y convertir a 8int (debe ser divisible por 32)

#define TILE 32 // Tile de salida que calcula cada bloque

// Params WMMA (variante int8)
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16
#define WARPS_X 2 // Warps en direccion col
#define WARPS_Y 2 // Warps en direccion fila
#define WARPS_PER_BLOCK (WARPS_X*WARPS_Y) // 4 warps -> 128 threads por bloque
#define K_TILE 128 // Cantidad de SNPs cargados a shared por iter

// Params WMMA (int4)
#define WMMA4_M 8
#define WMMA4_N 8
#define WMMA4_K 32
#define WARPS4_X 4 // Warps en direccion col
#define WARPS4_Y 4 // Warps en direccion fila
#define WARPS4_PER_BLOCK (WARPS4_X*WARPS4_Y) // 16 warps -> 512 threads por bloque
#define K_TILE4 128

// Nuevos params WMMA var 4. WMMA4_M, WMMA4_N y WMMA4_K quedan fijos por WMMA (int4)
#define TILE_NEW 40
#define WARPS_NEW_X 5
#define WARPS_NEW_Y 5
#define WARPS_NEW_PER_BLOCK (WARPS_NEW_X*WARPS_NEW_Y) // 25 warps -> 800 hilos (divisible entre 32)
#define K_TILE_NEW 160

// Nuevos params var 5 (pequeños)
#define TILE_NEW_LOW 24
#define WARPS_NEW_LOW_X 3
#define WARPS_NEW_LOW_Y 3
#define WARPS_NEW_LOW_PER_BLOCK (WARPS_NEW_LOW_X*WARPS_NEW_LOW_Y) // 9 warps -> 288 hilos
#define K_TILE_NEW_LOW 96

// Nuevos params var 6 (más pequeños)
#define TILE_NEW_LOWER 16
#define WARPS_NEW_LOWER_X 2
#define WARPS_NEW_LOWER_Y 2
#define WARPS_NEW_LOWER_PER_BLOCK (WARPS_NEW_LOWER_X*WARPS_NEW_LOWER_Y) // 4 warps -> 128 hilos
#define K_TILE_NEW_LOWER 64

#define CUDA_CHK(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char *file, int line, bool abort=true)
{
   if (code != cudaSuccess)
   {
      fprintf(stderr,"GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
      if (abort) exit(code);
   }
}

#define CUBLAS_CHK(ans) { cublasAssert((ans), __FILE__, __LINE__); }
inline void cublasAssert(cublasStatus_t code, const char *file, int line, bool abort=true)
{
    if (code != CUBLAS_STATUS_SUCCESS)
    {
        fprintf(stderr, "cuBLASassert: %s %s %d\n", cublasGetStatusString(code), file, line);
        if (abort) exit(code);
    }
}

int parse_int(char *str, int *valor_arg) {
    char *endptr;

    // Leo el argumento (debe ser un int)
    long value = strtol(str, &endptr, 10);

    // No se encontro un digito
    if (endptr == str) {
        return 1;
    }

    // El arg no es un digito
    if (*endptr != '\0') {
        return 2;
    }

    // No se permiten negativos
    if (value < 0) {
        return 3;
    }

    *valor_arg = (int)value;
    return 0;
}

void print_matrix(float *A, unsigned int altura, unsigned int ancho) {
    printf("[");
    for (int i = 0; i < altura; i++) {
        printf("[");
        for (int j = 0; j < ancho; j++) {
            if ((i==(altura-1)) && (j==(ancho-1))) {
                printf("%f]", A[i*ancho + j]);
            } else if (j==(ancho-1)) {
                printf("%f],\n", A[i*ancho + j]);
            } else {
                printf("%f, ", A[i*ancho + j]);
            }
        }
    }
    printf("]\n\n");
}

void generar_matriz_snp(float *h_X, unsigned int n, unsigned int m) {
    for (int i = 0; i < n * m; ++i) {
        h_X[i] = (float)(rand() % 3);
    }
}

// Convierte matriz de SNP a int8_t
__global__ void convertir_a_int8(float *X, int8_t *X8, long size) {
    long idx = blockIdx.x*blockDim.x + threadIdx.x;
    if (idx < size) {
        X8[idx] = (int8_t)X[idx];
    }
}

// Norma al cuadrado
__global__ void calc_norm_parcial(int8_t *X, int *partial, int n, int m) {
    int row = blockIdx.y;
    int idx = blockIdx.x*blockDim.x + threadIdx.x;

    int lane_idx = threadIdx.x % WARP_SIZE;
    int warp_idx = threadIdx.x / WARP_SIZE;

    int val = 0;

    if (row < n && idx < m) {
        int8_t x = X[row*m + idx];
        val = x*x;
    }

    // Reducción dentro del warp
    for (int offset = 16; offset > 0; offset=offset/2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    __syncwarp();

    __shared__ int warp_sums[BLOCK_SIZE_1D/32];

    if (lane_idx == 0) {
        warp_sums[warp_idx] = val;
    }

    __syncthreads();

    // El primer warp reduce las sumas parciales de cada warp (todo el bloque). Reduce BLOCK_SIZE_1D/32 elementos
    if (warp_idx == 0) {
        if (lane_idx < BLOCK_SIZE_1D/32) {
            val = warp_sums[lane_idx];
        } else {
            val = 0;
        }

        for (int offset = 16; offset > 0; offset=offset/2) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }

        if (lane_idx == 0) {
            partial[row*gridDim.x + blockIdx.x] = val;
        }
    }
}

__global__ void reduce_stage(int *input, int *output, int rows, int numCols) {
    int row = blockIdx.y;
    int idx = blockIdx.x*blockDim.x + threadIdx.x;

    int lane_idx = threadIdx.x % WARP_SIZE;
    int warp_idx = threadIdx.x / WARP_SIZE;

    int val = 0;

    if (row < rows && idx < numCols) {
        val = input[row*numCols+idx];
    }

    for (int offset = 16; offset > 0; offset=offset/2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    __shared__ int warp_sums[BLOCK_SIZE_1D/32];

    if (lane_idx == 0) {
        warp_sums[warp_idx] = val;
    }

    __syncthreads();

    if (warp_idx == 0) {
        if (lane_idx < BLOCK_SIZE_1D/32) {
            val = warp_sums[lane_idx];
        } else {
            val = 0;
        }

        for (int offset = 16; offset > 0; offset=offset/2) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }

        if (lane_idx == 0) {
            output[row*gridDim.x+blockIdx.x] = val;
        }
    }
}

void recursive_reduce(int *input, int *output, int rows, int cols){

    if (cols == 1) {
        CUDA_CHK(cudaMemcpy(output, input, rows*sizeof(int), cudaMemcpyDeviceToDevice));
        return;
    }

    int outCols = (cols+BLOCK_SIZE_1D-1)/BLOCK_SIZE_1D;

    int *output_reduce;
    CUDA_CHK(cudaMalloc(&output_reduce, rows*outCols*sizeof(int)));

    dim3 block(BLOCK_SIZE_1D);
    dim3 grid(outCols, rows);

    reduce_stage<<<grid, block>>>(input, output_reduce, rows, cols);

    recursive_reduce(output_reduce, output, rows, outCols);

    cudaFree(output_reduce);
}

// Calcula ||x_i||^2
void calc_norma_recu(int8_t *X, int *d_norm, int n, int m) {
    // Cantidad de sumas parciales que produce el primer kernel
    int partialCols = (m+BLOCK_SIZE_1D-1)/BLOCK_SIZE_1D;

    int *d_partial;
    CUDA_CHK(cudaMalloc(&d_partial, n*partialCols*sizeof(int)));

    dim3 block(BLOCK_SIZE_1D);
    dim3 grid(partialCols, n);

    // Sumas parciales por bloque de palabras
    calc_norm_parcial<<<grid, block>>>(X, d_partial, n, m);
    CUDA_CHK(cudaGetLastError());

    // Reducción recursiva hasta un Unico valor por individuo
    recursive_reduce(d_partial, d_norm, n, partialCols);

    CUDA_CHK(cudaGetLastError());

    CUDA_CHK(cudaFree(d_partial));
}

__global__ void calc_dist_wmma(int8_t *X, int *norm, float *D, int n, int m) {
    __shared__ int8_t shared_A[TILE][K_TILE];
    __shared__ int8_t shared_B[TILE][K_TILE];
    __shared__ int shared_C[TILE][TILE]; // Tile de salida en memoria compartida

    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Solo triangular superior (simetria)
    if (blockCol < blockRow) {
        return;
    }

    int lane = threadIdx.x; 
    int warp_idx = threadIdx.y;
    int warpRow = warp_idx/WARPS_X;
    int warpCol = warp_idx%WARPS_X;

    int t_idx = warp_idx*WARP_SIZE+lane;
    
    int rowsA_base = blockRow*TILE;
    int rowsB_base = blockCol*TILE;

    // signed char -> 8 bits
    nvcuda::wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, signed char, nvcuda::wmma::row_major> aFrag;
    nvcuda::wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, signed char, nvcuda::wmma::col_major> bFrag;
    nvcuda::wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, int> acc;
    nvcuda::wmma::fill_fragment(acc, 0);

    int numKTiles = (m+K_TILE-1)/K_TILE;

    for (int kt=0; kt<numKTiles; kt++) {
        int kBase = kt*K_TILE;

        for (int row=0; row<TILE; row++) {
            int col = t_idx;
            int global_col = kBase + col;

            int rowA = rowsA_base + row;
            if ((rowA < n) && (global_col < m)) {
                shared_A[row][col] = X[rowA*m + global_col];
            } else {
                shared_A[row][col] = 0;
            }

            int rowB = rowsB_base+row;
            if ((rowB < n) && (global_col < m)) {
                shared_B[row][col] = X[rowB*m + global_col];
            } else {
                shared_B[row][col] = 0;
            }
        }
        __syncthreads();

        for (int kk=0; kk < K_TILE; kk+=WMMA_K) {
            nvcuda::wmma::load_matrix_sync(aFrag, &shared_A[warpRow*WMMA_M][kk], K_TILE);
            nvcuda::wmma::load_matrix_sync(bFrag, &shared_B[warpCol*WMMA_N][kk], K_TILE);

            nvcuda::wmma::mma_sync(acc, aFrag, bFrag, acc);
        }
        __syncthreads();
    }

    // Cada warp guarda su sub-tile de 16x16 al tile de salida en shared
    nvcuda::wmma::store_matrix_sync(&shared_C[warpRow*WMMA_M][warpCol*WMMA_N], acc, TILE, nvcuda::wmma::mem_row_major);
    __syncthreads();

    // 128 hilos escriben las 32x32=1024 distancias combinando el producto con las normas
    for (int idx=t_idx; idx<TILE*TILE; idx+=WARPS_PER_BLOCK*WARP_SIZE) {
        int r = idx/TILE;
        int c = idx%TILE;

        int out_i = rowsA_base+r;
        int out_j = rowsB_base+c;

        if (out_i < n && out_j < n) {
            int prod_matrices = shared_C[r][c];
            float d2 = norm[out_i] + norm[out_j] - 2*prod_matrices;
            d2 = fmaxf(d2, 0); // No puedo tener valores negativos para la raiz
            float d = sqrtf(d2);

            D[out_i*n + out_j] = d;
            if (out_i != out_j) {
                D[out_j*n + out_i] = d;
            }
        }
    }
}

float* calcular_distancias_tensor_cores(float *d_X, float *d_D, unsigned int n, unsigned int m) {
    size_t nm = n*m;

    int8_t *d_X8;
    CUDA_CHK(cudaMalloc((void**)&d_X8, nm*sizeof(int8_t)));

    int blocks = (int)((nm+BLOCK_SIZE_1D-1)/BLOCK_SIZE_1D);
    convertir_a_int8<<<blocks, BLOCK_SIZE_1D>>>(d_X, d_X8, nm);
    CUDA_CHK(cudaGetLastError());

    int *d_norm;
    CUDA_CHK(cudaMalloc((void**)&d_norm, n*sizeof(int)));
    calc_norma_recu(d_X8, d_norm, n, m);
    CUDA_CHK(cudaGetLastError());

    dim3 block(WARP_SIZE, WARPS_PER_BLOCK);
    dim3 grid((n+TILE-1)/TILE, (n+TILE-1)/TILE);
    calc_dist_wmma<<<grid, block>>>(d_X8, d_norm, d_D, n, m);

    CUDA_CHK(cudaGetLastError());

    CUDA_CHK(cudaFree(d_X8));
    CUDA_CHK(cudaFree(d_norm));

    return d_D;
}

// Agrupa 8 valores int8 (0,1,2) consecutivos en una palabra de 32 bits 4 bits por valor
__global__ void agrupar_s4(int8_t *X8, uint32_t *X4, long n, long wordsPerRow) {
    long idx = blockIdx.x*blockDim.x + threadIdx.x;
    long total = n*wordsPerRow;
    if (idx >= total) {
        return;
    }

    long row = idx/wordsPerRow;
    long wcol = idx%wordsPerRow;
    long base = row*(wordsPerRow*8) + wcol*8;

    uint32_t word = 0;
    for (int i=0; i<8; i++) {
        uint32_t v = X8[base+i] & 0xF;
        word |= (v << (i*4));
    }
    X4[idx] = word;
}

__global__ void calc_dist_wmma_s4(uint32_t *X4, int *norm, float *D, int n, int m) {
    // Tiles de entrada agrupados en memoria compartida (K_TILE4/8 palabras por fila)
    __shared__ uint32_t shared_A[TILE][K_TILE4/8];
    __shared__ uint32_t shared_B[TILE][K_TILE4/8];
    __shared__ int shared_C[TILE][TILE];

    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Solo triangular superior (simetria)
    if (blockCol < blockRow) {
        return;
    }

    int lane = threadIdx.x;
    int warp_idx = threadIdx.y;
    int warpRow = warp_idx/WARPS4_X;
    int warpCol = warp_idx%WARPS4_X;

    int t_idx = warp_idx*WARP_SIZE+lane;

    int rowsA_base = blockRow*TILE;
    int rowsB_base = blockCol*TILE;

    int wordsPerKTile = K_TILE4/8;
    int wordsPerRow = m/8;

    nvcuda::wmma::fragment<wmma::matrix_a, WMMA4_M, WMMA4_N, WMMA4_K, nvcuda::wmma::experimental::precision::s4, nvcuda::wmma::row_major> aFrag;
    nvcuda::wmma::fragment<wmma::matrix_b, WMMA4_M, WMMA4_N, WMMA4_K, nvcuda::wmma::experimental::precision::s4, nvcuda::wmma::col_major> bFrag;
    nvcuda::wmma::fragment<wmma::accumulator, WMMA4_M, WMMA4_N, WMMA4_K, int> acc;
    nvcuda::wmma::fill_fragment(acc, 0);

    int numKTiles = (m+K_TILE4-1)/K_TILE4;

    int row  = t_idx / wordsPerKTile;
    int wcol = t_idx % wordsPerKTile;

    for (int kt=0; kt<numKTiles; kt++) {
        int kBaseWord = kt*wordsPerKTile;
        int global_word_col = kBaseWord + wcol;

        int rowA = rowsA_base + row;
        if (rowA < n && global_word_col < wordsPerRow) {
            shared_A[row][wcol] = X4[rowA*wordsPerRow + global_word_col];
        } else {
            shared_A[row][wcol] = 0;
        }

        int rowB = rowsB_base + row;
        if (rowB < n && global_word_col < wordsPerRow) {
            shared_B[row][wcol] = X4[rowB*wordsPerRow + global_word_col];
        } else {
            shared_B[row][wcol] = 0;
        }
        __syncthreads();

        for (int kk=0; kk<K_TILE4; kk+=WMMA4_K) {
            int kk_word = kk/8; // WMMA4_K=32 elementos = 4 palabras
            nvcuda::wmma::load_matrix_sync(aFrag, &shared_A[warpRow*WMMA4_M][kk_word], K_TILE4);
            nvcuda::wmma::load_matrix_sync(bFrag, &shared_B[warpCol*WMMA4_N][kk_word], K_TILE4);

            nvcuda::wmma::mma_sync(acc, aFrag, bFrag, acc);
        }
        __syncthreads();
    }

    // Cada warp guarda su subtile de 8x8 al tile de salida en shared
    nvcuda::wmma::store_matrix_sync(&shared_C[warpRow*WMMA4_M][warpCol*WMMA4_N], acc, TILE, nvcuda::wmma::mem_row_major);
    __syncthreads();

    for (int idx=t_idx; idx < TILE*TILE; idx += WARPS4_PER_BLOCK*WARP_SIZE) {
        int r = idx/TILE;
        int c = idx%TILE;

        int out_i = rowsA_base+r;
        int out_j = rowsB_base+c;

        if (out_i < n && out_j < n) {
            int prod_matrices = shared_C[r][c];
            float d2 = norm[out_i] + norm[out_j] - 2*prod_matrices;
            d2 = fmaxf(d2, 0);
            float d = sqrtf(d2);

            D[out_i*n + out_j] = d;
            if (out_i != out_j) {
                D[out_j*n + out_i] = d;
            }
        }
    }
}

__global__ void calc_dist_wmma_s4_v3(uint32_t *X4, int *norm, float *D, int n, int m) {
    // Tiles de entrada agrupados en memoria compartida (K_TILE4/8 palabras por fila)
    __shared__ uint32_t shared_A[TILE][K_TILE4/8];
    __shared__ uint32_t shared_B[TILE][K_TILE4/8];
    __shared__ int shared_C[TILE][TILE];
    __shared__ int shared_C_T[TILE][TILE + 1]; // +1 evita conflicto al transponer

    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Solo triangular superior (simetria)
    if (blockCol < blockRow) {
        return;
    }

    int lane = threadIdx.x;
    int warp_idx = threadIdx.y;
    int warpRow = warp_idx/WARPS4_X;
    int warpCol = warp_idx%WARPS4_X;

    int t_idx = warp_idx*WARP_SIZE + lane;
    int numThreads = WARPS4_PER_BLOCK*WARP_SIZE;

    int rowsA_base = blockRow*TILE;
    int rowsB_base = blockCol*TILE;

    int wordsPerKTile = K_TILE4/8;
    int wordsPerRow = m/8;

    nvcuda::wmma::fragment<wmma::matrix_a, WMMA4_M, WMMA4_N, WMMA4_K, nvcuda::wmma::experimental::precision::s4, nvcuda::wmma::row_major> aFrag;
    nvcuda::wmma::fragment<wmma::matrix_b, WMMA4_M, WMMA4_N, WMMA4_K, nvcuda::wmma::experimental::precision::s4, nvcuda::wmma::col_major> bFrag;
    nvcuda::wmma::fragment<wmma::accumulator, WMMA4_M, WMMA4_N, WMMA4_K, int> acc;
    nvcuda::wmma::fill_fragment(acc, 0);

    int numKTiles = (m+K_TILE4-1)/K_TILE4;

    int row  = t_idx / wordsPerKTile;
    int wcol = t_idx % wordsPerKTile;

    for (int kt=0; kt<numKTiles; kt++) {
        int kBaseWord = kt*wordsPerKTile;
        int global_word_col = kBaseWord + wcol;

        int rowA = rowsA_base + row;
        if (rowA < n && global_word_col < wordsPerRow) {
            shared_A[row][wcol] = X4[rowA*wordsPerRow + global_word_col];
        } else {
            shared_A[row][wcol] = 0;
        }

        int rowB = rowsB_base + row;
        if (rowB < n && global_word_col < wordsPerRow) {
            shared_B[row][wcol] = X4[rowB*wordsPerRow + global_word_col];
        } else {
            shared_B[row][wcol] = 0;
        }
        __syncthreads();

        for (int kk=0; kk<K_TILE4; kk+=WMMA4_K) {
            int kk_word = kk/8; // WMMA4_K=32 elementos = 4 palabras
            nvcuda::wmma::load_matrix_sync(aFrag, &shared_A[warpRow*WMMA4_M][kk_word], K_TILE4);
            nvcuda::wmma::load_matrix_sync(bFrag, &shared_B[warpCol*WMMA4_N][kk_word], K_TILE4);

            nvcuda::wmma::mma_sync(acc, aFrag, bFrag, acc);
        }
        __syncthreads();
    }

    // Cada warp guarda su subtile de 8x8 al tile de salida en shared
    nvcuda::wmma::store_matrix_sync(&shared_C[warpRow*WMMA4_M][warpCol*WMMA4_N], acc, TILE, nvcuda::wmma::mem_row_major);
    __syncthreads();

    // Guardo en shared la traspuestra 
    for (int idx=t_idx; idx < TILE*TILE; idx+=numThreads) {
        int r = idx/TILE;
        int c = idx%TILE;
        shared_C_T[c][r] = shared_C[r][c];
    }
    __syncthreads();

    // Separo escritura de traingulo inf y sup para tener acceso coalasced a memoria global
    for (int idx=t_idx; idx < TILE*TILE; idx+=numThreads) {
        int r = idx/TILE;
        int c = idx%TILE;

        int out_i = rowsA_base+r;
        int out_j = rowsB_base+c;

        if (out_i < n && out_j < n) {
            int prod_matrices = shared_C[r][c];
            float d2 = norm[out_i] + norm[out_j] - 2*prod_matrices;
            d2 = fmaxf(d2, 0);
            float d = sqrtf(d2);
            D[out_i*n + out_j] = d;
        }
    }

    for (int idx=t_idx; idx < TILE*TILE; idx+=numThreads) {
        int rr = idx/TILE;
        int cc = idx%TILE;

        int out_j = rowsB_base + rr;
        int out_i = rowsA_base + cc;

        if (out_i < n && out_j < n && out_i != out_j) {
            int prod_matrices = shared_C_T[rr][cc];
            float d2 = norm[out_i] + norm[out_j] - 2*prod_matrices;
            d2 = fmaxf(d2, 0);
            float d = sqrtf(d2);
            D[out_j*n + out_i] = d;
        }
    }
}

float* calcular_distancias_tensor_cores_s4(float *d_X, float *d_D, unsigned int n, unsigned int m) {
    if (m % 32 != 0) {
        fprintf(stderr, "\nERROR: La variante 2 requiere que m sea multiplo de 32.\n");
        exit(1);
    }

    size_t nm = n*m;

    int8_t *d_X8;
    CUDA_CHK(cudaMalloc((void**)&d_X8, nm*sizeof(int8_t)));

    int blocks = (int)((nm+BLOCK_SIZE_1D-1)/BLOCK_SIZE_1D);
    convertir_a_int8<<<blocks, BLOCK_SIZE_1D>>>(d_X, d_X8, nm);
    CUDA_CHK(cudaGetLastError());

    int *d_norm;
    CUDA_CHK(cudaMalloc((void**)&d_norm, n*sizeof(int)));
    calc_norma_recu(d_X8, d_norm, n, m);
    CUDA_CHK(cudaGetLastError());

    // Agrupo int8 -> s4 (4 bits), 8 valores por palabra de 32 bits
    long wordsPerRow = m/8;
    uint32_t *d_X4;
    CUDA_CHK(cudaMalloc((void**)&d_X4, n*wordsPerRow*sizeof(uint32_t)));

    long total_words = n*wordsPerRow;
    int blocks_agrup = (int)((total_words+BLOCK_SIZE_1D-1)/BLOCK_SIZE_1D);
    agrupar_s4<<<blocks_agrup, BLOCK_SIZE_1D>>>(d_X8, d_X4, n, wordsPerRow);
    CUDA_CHK(cudaGetLastError());

    dim3 block(WARP_SIZE, WARPS4_PER_BLOCK); // (32, 16) = 512 hilos
    dim3 grid((n+TILE-1)/TILE, (n+TILE-1)/TILE);
    calc_dist_wmma_s4<<<grid, block>>>(d_X4, d_norm, d_D, n, m);
    CUDA_CHK(cudaGetLastError());

    CUDA_CHK(cudaFree(d_X8));
    CUDA_CHK(cudaFree(d_norm));
    CUDA_CHK(cudaFree(d_X4));

    return d_D;
}

float* calcular_distancias_tensor_cores_s4_v3(float *d_X, float *d_D, unsigned int n, unsigned int m) {
    if (m % 32 != 0) {
        fprintf(stderr, "\nERROR: La variante 3 requiere que m sea multiplo de 32.\n");
        exit(1);
    }

    size_t nm = n*m;

    int8_t *d_X8;
    CUDA_CHK(cudaMalloc((void**)&d_X8, nm*sizeof(int8_t)));

    int blocks = (int)((nm+BLOCK_SIZE_1D-1)/BLOCK_SIZE_1D);
    convertir_a_int8<<<blocks, BLOCK_SIZE_1D>>>(d_X, d_X8, nm);
    CUDA_CHK(cudaGetLastError());

    int *d_norm;
    CUDA_CHK(cudaMalloc((void**)&d_norm, n*sizeof(int)));
    calc_norma_recu(d_X8, d_norm, n, m);
    CUDA_CHK(cudaGetLastError());

    // Agrupo int8 -> s4 (4 bits), 8 valores por palabra de 32 bits
    long wordsPerRow = m/8;
    uint32_t *d_X4;
    CUDA_CHK(cudaMalloc((void**)&d_X4, n*wordsPerRow*sizeof(uint32_t)));

    long total_words = n*wordsPerRow;
    int blocks_agrup = (int)((total_words+BLOCK_SIZE_1D-1)/BLOCK_SIZE_1D);
    agrupar_s4<<<blocks_agrup, BLOCK_SIZE_1D>>>(d_X8, d_X4, n, wordsPerRow);
    CUDA_CHK(cudaGetLastError());

    dim3 block(WARP_SIZE, WARPS4_PER_BLOCK); // (32, 16) = 512 hilos
    dim3 grid((n+TILE-1)/TILE, (n+TILE-1)/TILE);
    calc_dist_wmma_s4_v3<<<grid, block>>>(d_X4, d_norm, d_D, n, m);
    CUDA_CHK(cudaGetLastError());

    CUDA_CHK(cudaFree(d_X8));
    CUDA_CHK(cudaFree(d_norm));
    CUDA_CHK(cudaFree(d_X4));

    return d_D;
}

__global__ void calc_dist_wmma_s4_new_params(uint32_t *X4, int *norm, float *D, int n, int m) {
    __shared__ uint32_t shared_A[TILE_NEW][K_TILE_NEW/8];
    __shared__ uint32_t shared_B[TILE_NEW][K_TILE_NEW/8];
    __shared__ int shared_C[TILE_NEW][TILE_NEW];
    __shared__ int shared_C_T[TILE_NEW][TILE_NEW + 1]; // +1 evita conflicto al transponer

    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Solo triangular superior (simetria)
    if (blockCol < blockRow) {
        return;
    }

    int lane = threadIdx.x;
    int warp_idx = threadIdx.y;
    int warpRow = warp_idx/WARPS_NEW_X;
    int warpCol = warp_idx%WARPS_NEW_X;

    int t_idx = warp_idx*WARP_SIZE + lane;
    int numThreads = WARPS_NEW_PER_BLOCK*WARP_SIZE;

    int rowsA_base = blockRow*TILE_NEW;
    int rowsB_base = blockCol*TILE_NEW;

    int wordsPerKTile = K_TILE_NEW/8;
    int wordsPerRow = m/8;

    nvcuda::wmma::fragment<wmma::matrix_a, WMMA4_M, WMMA4_N, WMMA4_K, nvcuda::wmma::experimental::precision::s4, nvcuda::wmma::row_major> aFrag;
    nvcuda::wmma::fragment<wmma::matrix_b, WMMA4_M, WMMA4_N, WMMA4_K, nvcuda::wmma::experimental::precision::s4, nvcuda::wmma::col_major> bFrag;
    nvcuda::wmma::fragment<wmma::accumulator, WMMA4_M, WMMA4_N, WMMA4_K, int> acc;
    nvcuda::wmma::fill_fragment(acc, 0);

    int numKTiles = (m+K_TILE_NEW-1)/K_TILE_NEW;

    int row  = t_idx / wordsPerKTile;
    int wcol = t_idx % wordsPerKTile;

    for (int kt=0; kt<numKTiles; kt++) {
        int kBaseWord = kt*wordsPerKTile;
        int global_word_col = kBaseWord + wcol;

        int rowA = rowsA_base + row;
        if (rowA < n && global_word_col < wordsPerRow) {
            shared_A[row][wcol] = X4[rowA*wordsPerRow + global_word_col];
        } else {
            shared_A[row][wcol] = 0;
        }

        int rowB = rowsB_base + row;
        if (rowB < n && global_word_col < wordsPerRow) {
            shared_B[row][wcol] = X4[rowB*wordsPerRow + global_word_col];
        } else {
            shared_B[row][wcol] = 0;
        }
        __syncthreads();

        for (int kk=0; kk<K_TILE_NEW; kk+=WMMA4_K) {
            int kk_word = kk/8; // WMMA4_K=32 elementos = 4 palabras
            nvcuda::wmma::load_matrix_sync(aFrag, &shared_A[warpRow*WMMA4_M][kk_word], K_TILE_NEW);
            nvcuda::wmma::load_matrix_sync(bFrag, &shared_B[warpCol*WMMA4_N][kk_word], K_TILE_NEW);

            nvcuda::wmma::mma_sync(acc, aFrag, bFrag, acc);
        }
        __syncthreads();
    }

    // Cada warp guarda su subtile de 8x8 al tile de salida en shared
    nvcuda::wmma::store_matrix_sync(&shared_C[warpRow*WMMA4_M][warpCol*WMMA4_N], acc, TILE_NEW, nvcuda::wmma::mem_row_major);
    __syncthreads();

    // Guardo en shared la traspuestra 
    for (int idx=t_idx; idx < TILE_NEW*TILE_NEW; idx+=numThreads) {
        int r = idx/TILE_NEW;
        int c = idx%TILE_NEW;
        shared_C_T[c][r] = shared_C[r][c];
    }
    __syncthreads();

    // Separo escritura de traingulo inf y sup para tener acceso coalasced a memoria global
    for (int idx=t_idx; idx < TILE_NEW*TILE_NEW; idx+=numThreads) {
        int r = idx/TILE_NEW;
        int c = idx%TILE_NEW;

        int out_i = rowsA_base+r;
        int out_j = rowsB_base+c;

        if (out_i < n && out_j < n) {
            int prod_matrices = shared_C[r][c];
            float d2 = norm[out_i] + norm[out_j] - 2*prod_matrices;
            d2 = fmaxf(d2, 0);
            float d = sqrtf(d2);
            D[out_i*n + out_j] = d;
        }
    }

    for (int idx=t_idx; idx < TILE_NEW*TILE_NEW; idx+=numThreads) {
        int rr = idx/TILE_NEW;
        int cc = idx%TILE_NEW;

        int out_j = rowsB_base + rr;
        int out_i = rowsA_base + cc;

        if (out_i < n && out_j < n && out_i != out_j) {
            int prod_matrices = shared_C_T[rr][cc];
            float d2 = norm[out_i] + norm[out_j] - 2*prod_matrices;
            d2 = fmaxf(d2, 0);
            float d = sqrtf(d2);
            D[out_j*n + out_i] = d;
        }
    }
}


float* calcular_distancias_tensor_cores_s4_new_params(float *d_X, float *d_D, unsigned int n, unsigned int m) {
    if (m % 32 != 0) {
        fprintf(stderr, "\nERROR: La variante 4 requiere que m sea multiplo de 32.\n");
        exit(1);
    }

    size_t nm = n*m;

    int8_t *d_X8;
    CUDA_CHK(cudaMalloc((void**)&d_X8, nm*sizeof(int8_t)));

    int blocks = (int)((nm+BLOCK_SIZE_1D-1)/BLOCK_SIZE_1D);
    convertir_a_int8<<<blocks, BLOCK_SIZE_1D>>>(d_X, d_X8, nm);
    CUDA_CHK(cudaGetLastError());

    int *d_norm;
    CUDA_CHK(cudaMalloc((void**)&d_norm, n*sizeof(int)));
    calc_norma_recu(d_X8, d_norm, n, m);
    CUDA_CHK(cudaGetLastError());

    // Agrupo int8 -> s4 (4 bits), 8 valores por palabra de 32 bits
    long wordsPerRow = m/8;
    uint32_t *d_X4;
    CUDA_CHK(cudaMalloc((void**)&d_X4, n*wordsPerRow*sizeof(uint32_t)));

    long total_words = n*wordsPerRow;
    int blocks_agrup = (int)((total_words+BLOCK_SIZE_1D-1)/BLOCK_SIZE_1D);
    agrupar_s4<<<blocks_agrup, BLOCK_SIZE_1D>>>(d_X8, d_X4, n, wordsPerRow);
    CUDA_CHK(cudaGetLastError());

    dim3 block(WARP_SIZE, WARPS_NEW_PER_BLOCK);
    dim3 grid((n+TILE_NEW-1)/TILE_NEW, (n+TILE_NEW-1)/TILE_NEW);
    calc_dist_wmma_s4_new_params<<<grid, block>>>(d_X4, d_norm, d_D, n, m);
    CUDA_CHK(cudaGetLastError());

    CUDA_CHK(cudaFree(d_X8));
    CUDA_CHK(cudaFree(d_norm));
    CUDA_CHK(cudaFree(d_X4));

    return d_D;
}


__global__ void calc_dist_wmma_s4_new_params_low(uint32_t *X4, int *norm, float *D, int n, int m) {
    __shared__ uint32_t shared_A[TILE_NEW_LOW][K_TILE_NEW_LOW/8];
    __shared__ uint32_t shared_B[TILE_NEW_LOW][K_TILE_NEW_LOW/8];
    __shared__ int shared_C[TILE_NEW_LOW][TILE_NEW_LOW];
    __shared__ int shared_C_T[TILE_NEW_LOW][TILE_NEW_LOW + 1]; // +1 evita conflicto al transponer

    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Solo triangular superior (simetria)
    if (blockCol < blockRow) {
        return;
    }

    int lane = threadIdx.x;
    int warp_idx = threadIdx.y;
    int warpRow = warp_idx/WARPS_NEW_LOW_X;
    int warpCol = warp_idx%WARPS_NEW_LOW_X;

    int t_idx = warp_idx*WARP_SIZE + lane;
    int numThreads = WARPS_NEW_LOW_PER_BLOCK*WARP_SIZE;

    int rowsA_base = blockRow*TILE_NEW_LOW;
    int rowsB_base = blockCol*TILE_NEW_LOW;

    int wordsPerKTile = K_TILE_NEW_LOW/8;
    int wordsPerRow = m/8;

    nvcuda::wmma::fragment<wmma::matrix_a, WMMA4_M, WMMA4_N, WMMA4_K, nvcuda::wmma::experimental::precision::s4, nvcuda::wmma::row_major> aFrag;
    nvcuda::wmma::fragment<wmma::matrix_b, WMMA4_M, WMMA4_N, WMMA4_K, nvcuda::wmma::experimental::precision::s4, nvcuda::wmma::col_major> bFrag;
    nvcuda::wmma::fragment<wmma::accumulator, WMMA4_M, WMMA4_N, WMMA4_K, int> acc;
    nvcuda::wmma::fill_fragment(acc, 0);

    int numKTiles = (m+K_TILE_NEW_LOW-1)/K_TILE_NEW_LOW;

    int row  = t_idx / wordsPerKTile;
    int wcol = t_idx % wordsPerKTile;

    for (int kt=0; kt<numKTiles; kt++) {
        int kBaseWord = kt*wordsPerKTile;
        int global_word_col = kBaseWord + wcol;

        int rowA = rowsA_base + row;
        if (rowA < n && global_word_col < wordsPerRow) {
            shared_A[row][wcol] = X4[rowA*wordsPerRow + global_word_col];
        } else {
            shared_A[row][wcol] = 0;
        }

        int rowB = rowsB_base + row;
        if (rowB < n && global_word_col < wordsPerRow) {
            shared_B[row][wcol] = X4[rowB*wordsPerRow + global_word_col];
        } else {
            shared_B[row][wcol] = 0;
        }
        __syncthreads();

        for (int kk=0; kk<K_TILE_NEW_LOW; kk+=WMMA4_K) {
            int kk_word = kk/8; // WMMA4_K=32 elementos = 4 palabras
            nvcuda::wmma::load_matrix_sync(aFrag, &shared_A[warpRow*WMMA4_M][kk_word], K_TILE_NEW_LOW);
            nvcuda::wmma::load_matrix_sync(bFrag, &shared_B[warpCol*WMMA4_N][kk_word], K_TILE_NEW_LOW);

            nvcuda::wmma::mma_sync(acc, aFrag, bFrag, acc);
        }
        __syncthreads();
    }

    // Cada warp guarda su subtile de 8x8 al tile de salida en shared
    nvcuda::wmma::store_matrix_sync(&shared_C[warpRow*WMMA4_M][warpCol*WMMA4_N], acc, TILE_NEW_LOW, nvcuda::wmma::mem_row_major);
    __syncthreads();

    // Guardo en shared la traspuestra 
    for (int idx=t_idx; idx < TILE_NEW_LOW*TILE_NEW_LOW; idx+=numThreads) {
        int r = idx/TILE_NEW_LOW;
        int c = idx%TILE_NEW_LOW;
        shared_C_T[c][r] = shared_C[r][c];
    }
    __syncthreads();

    // Separo escritura de traingulo inf y sup para tener acceso coalasced a memoria global
    for (int idx=t_idx; idx < TILE_NEW_LOW*TILE_NEW_LOW; idx+=numThreads) {
        int r = idx/TILE_NEW_LOW;
        int c = idx%TILE_NEW_LOW;

        int out_i = rowsA_base+r;
        int out_j = rowsB_base+c;

        if (out_i < n && out_j < n) {
            int prod_matrices = shared_C[r][c];
            float d2 = norm[out_i] + norm[out_j] - 2*prod_matrices;
            d2 = fmaxf(d2, 0);
            float d = sqrtf(d2);
            D[out_i*n + out_j] = d;
        }
    }

    for (int idx=t_idx; idx < TILE_NEW_LOW*TILE_NEW_LOW; idx+=numThreads) {
        int rr = idx/TILE_NEW_LOW;
        int cc = idx%TILE_NEW_LOW;

        int out_j = rowsB_base + rr;
        int out_i = rowsA_base + cc;

        if (out_i < n && out_j < n && out_i != out_j) {
            int prod_matrices = shared_C_T[rr][cc];
            float d2 = norm[out_i] + norm[out_j] - 2*prod_matrices;
            d2 = fmaxf(d2, 0);
            float d = sqrtf(d2);
            D[out_j*n + out_i] = d;
        }
    }
}


float* calcular_distancias_tensor_cores_s4_new_params_low(float *d_X, float *d_D, unsigned int n, unsigned int m) {
    if (m % 32 != 0) {
        fprintf(stderr, "\nERROR: La variante 5 requiere que m sea multiplo de 32.\n");
        exit(1);
    }

    size_t nm = n*m;

    int8_t *d_X8;
    CUDA_CHK(cudaMalloc((void**)&d_X8, nm*sizeof(int8_t)));

    int blocks = (int)((nm+BLOCK_SIZE_1D-1)/BLOCK_SIZE_1D);
    convertir_a_int8<<<blocks, BLOCK_SIZE_1D>>>(d_X, d_X8, nm);
    CUDA_CHK(cudaGetLastError());

    int *d_norm;
    CUDA_CHK(cudaMalloc((void**)&d_norm, n*sizeof(int)));
    calc_norma_recu(d_X8, d_norm, n, m);
    CUDA_CHK(cudaGetLastError());

    // Agrupo int8 -> s4 (4 bits), 8 valores por palabra de 32 bits
    long wordsPerRow = m/8;
    uint32_t *d_X4;
    CUDA_CHK(cudaMalloc((void**)&d_X4, n*wordsPerRow*sizeof(uint32_t)));

    long total_words = n*wordsPerRow;
    int blocks_agrup = (int)((total_words+BLOCK_SIZE_1D-1)/BLOCK_SIZE_1D);
    agrupar_s4<<<blocks_agrup, BLOCK_SIZE_1D>>>(d_X8, d_X4, n, wordsPerRow);
    CUDA_CHK(cudaGetLastError());

    dim3 block(WARP_SIZE, WARPS_NEW_LOW_PER_BLOCK);
    dim3 grid((n+TILE_NEW_LOW-1)/TILE_NEW_LOW, (n+TILE_NEW_LOW-1)/TILE_NEW_LOW);
    calc_dist_wmma_s4_new_params_low<<<grid, block>>>(d_X4, d_norm, d_D, n, m);
    CUDA_CHK(cudaGetLastError());

    CUDA_CHK(cudaFree(d_X8));
    CUDA_CHK(cudaFree(d_norm));
    CUDA_CHK(cudaFree(d_X4));

    return d_D;
}


__global__ void calc_dist_wmma_s4_new_params_lower(uint32_t *X4, int *norm, float *D, int n, int m) {
    __shared__ uint32_t shared_A[TILE_NEW_LOWER][K_TILE_NEW_LOWER/8];
    __shared__ uint32_t shared_B[TILE_NEW_LOWER][K_TILE_NEW_LOWER/8];
    __shared__ int shared_C[TILE_NEW_LOWER][TILE_NEW_LOWER];
    __shared__ int shared_C_T[TILE_NEW_LOWER][TILE_NEW_LOWER + 1]; // +1 evita conflicto al transponer

    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Solo triangular superior (simetria)
    if (blockCol < blockRow) {
        return;
    }

    int lane = threadIdx.x;
    int warp_idx = threadIdx.y;
    int warpRow = warp_idx/WARPS_NEW_LOWER_X;
    int warpCol = warp_idx%WARPS_NEW_LOWER_X;

    int t_idx = warp_idx*WARP_SIZE + lane;
    int numThreads = WARPS_NEW_LOWER_PER_BLOCK*WARP_SIZE;

    int rowsA_base = blockRow*TILE_NEW_LOWER;
    int rowsB_base = blockCol*TILE_NEW_LOWER;

    int wordsPerKTile = K_TILE_NEW_LOWER/8;
    int wordsPerRow = m/8;

    nvcuda::wmma::fragment<wmma::matrix_a, WMMA4_M, WMMA4_N, WMMA4_K, nvcuda::wmma::experimental::precision::s4, nvcuda::wmma::row_major> aFrag;
    nvcuda::wmma::fragment<wmma::matrix_b, WMMA4_M, WMMA4_N, WMMA4_K, nvcuda::wmma::experimental::precision::s4, nvcuda::wmma::col_major> bFrag;
    nvcuda::wmma::fragment<wmma::accumulator, WMMA4_M, WMMA4_N, WMMA4_K, int> acc;
    nvcuda::wmma::fill_fragment(acc, 0);

    int numKTiles = (m+K_TILE_NEW_LOWER-1)/K_TILE_NEW_LOWER;

    int row  = t_idx / wordsPerKTile;
    int wcol = t_idx % wordsPerKTile;

    for (int kt=0; kt<numKTiles; kt++) {
        int kBaseWord = kt*wordsPerKTile;
        int global_word_col = kBaseWord + wcol;

        int rowA = rowsA_base + row;
        if (rowA < n && global_word_col < wordsPerRow) {
            shared_A[row][wcol] = X4[rowA*wordsPerRow + global_word_col];
        } else {
            shared_A[row][wcol] = 0;
        }

        int rowB = rowsB_base + row;
        if (rowB < n && global_word_col < wordsPerRow) {
            shared_B[row][wcol] = X4[rowB*wordsPerRow + global_word_col];
        } else {
            shared_B[row][wcol] = 0;
        }
        __syncthreads();

        for (int kk=0; kk<K_TILE_NEW_LOWER; kk+=WMMA4_K) {
            int kk_word = kk/8; // WMMA4_K=32 elementos = 4 palabras
            nvcuda::wmma::load_matrix_sync(aFrag, &shared_A[warpRow*WMMA4_M][kk_word], K_TILE_NEW_LOWER);
            nvcuda::wmma::load_matrix_sync(bFrag, &shared_B[warpCol*WMMA4_N][kk_word], K_TILE_NEW_LOWER);

            nvcuda::wmma::mma_sync(acc, aFrag, bFrag, acc);
        }
        __syncthreads();
    }

    // Cada warp guarda su subtile de 8x8 al tile de salida en shared
    nvcuda::wmma::store_matrix_sync(&shared_C[warpRow*WMMA4_M][warpCol*WMMA4_N], acc, TILE_NEW_LOWER, nvcuda::wmma::mem_row_major);
    __syncthreads();

    // Guardo en shared la traspuestra 
    for (int idx=t_idx; idx < TILE_NEW_LOWER*TILE_NEW_LOWER; idx+=numThreads) {
        int r = idx/TILE_NEW_LOWER;
        int c = idx%TILE_NEW_LOWER;
        shared_C_T[c][r] = shared_C[r][c];
    }
    __syncthreads();

    // Separo escritura de traingulo inf y sup para tener acceso coalasced a memoria global
    for (int idx=t_idx; idx < TILE_NEW_LOWER*TILE_NEW_LOWER; idx+=numThreads) {
        int r = idx/TILE_NEW_LOWER;
        int c = idx%TILE_NEW_LOWER;

        int out_i = rowsA_base+r;
        int out_j = rowsB_base+c;

        if (out_i < n && out_j < n) {
            int prod_matrices = shared_C[r][c];
            float d2 = norm[out_i] + norm[out_j] - 2*prod_matrices;
            d2 = fmaxf(d2, 0);
            float d = sqrtf(d2);
            D[out_i*n + out_j] = d;
        }
    }

    for (int idx=t_idx; idx < TILE_NEW_LOWER*TILE_NEW_LOWER; idx+=numThreads) {
        int rr = idx/TILE_NEW_LOWER;
        int cc = idx%TILE_NEW_LOWER;

        int out_j = rowsB_base + rr;
        int out_i = rowsA_base + cc;

        if (out_i < n && out_j < n && out_i != out_j) {
            int prod_matrices = shared_C_T[rr][cc];
            float d2 = norm[out_i] + norm[out_j] - 2*prod_matrices;
            d2 = fmaxf(d2, 0);
            float d = sqrtf(d2);
            D[out_j*n + out_i] = d;
        }
    }
}


float* calcular_distancias_tensor_cores_s4_new_params_lower(float *d_X, float *d_D, unsigned int n, unsigned int m) {
    if (m % 32 != 0) {
        fprintf(stderr, "\nERROR: La variante 6 requiere que m sea multiplo de 32.\n");
        exit(1);
    }

    size_t nm = n*m;

    int8_t *d_X8;
    CUDA_CHK(cudaMalloc((void**)&d_X8, nm*sizeof(int8_t)));

    int blocks = (int)((nm+BLOCK_SIZE_1D-1)/BLOCK_SIZE_1D);
    convertir_a_int8<<<blocks, BLOCK_SIZE_1D>>>(d_X, d_X8, nm);
    CUDA_CHK(cudaGetLastError());

    int *d_norm;
    CUDA_CHK(cudaMalloc((void**)&d_norm, n*sizeof(int)));
    calc_norma_recu(d_X8, d_norm, n, m);
    CUDA_CHK(cudaGetLastError());

    // Agrupo int8 -> s4 (4 bits), 8 valores por palabra de 32 bits
    long wordsPerRow = m/8;
    uint32_t *d_X4;
    CUDA_CHK(cudaMalloc((void**)&d_X4, n*wordsPerRow*sizeof(uint32_t)));

    long total_words = n*wordsPerRow;
    int blocks_agrup = (int)((total_words+BLOCK_SIZE_1D-1)/BLOCK_SIZE_1D);
    agrupar_s4<<<blocks_agrup, BLOCK_SIZE_1D>>>(d_X8, d_X4, n, wordsPerRow);
    CUDA_CHK(cudaGetLastError());

    dim3 block(WARP_SIZE, WARPS_NEW_LOWER_PER_BLOCK);
    dim3 grid((n+TILE_NEW_LOWER-1)/TILE_NEW_LOWER, (n+TILE_NEW_LOWER-1)/TILE_NEW_LOWER);
    calc_dist_wmma_s4_new_params_lower<<<grid, block>>>(d_X4, d_norm, d_D, n, m);
    CUDA_CHK(cudaGetLastError());

    CUDA_CHK(cudaFree(d_X8));
    CUDA_CHK(cudaFree(d_norm));
    CUDA_CHK(cudaFree(d_X4));

    return d_D;
}

__global__ void kernel_distancias_cublas(float* buffer_syrk, float* D, unsigned int n) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n && j < n && i <= j) {
        float XXij = buffer_syrk[i + j*n];
        float Nii = buffer_syrk[i + i*n];
        float Njj = buffer_syrk[j + j*n];

        float d2 = Nii + Njj - 2*XXij;
        float d = sqrtf(fmaxf(d2, 0.0f));

        D[i*n + j] = d;
        if (i != j) {
            D[j*n + i] = d;
        }
    }
}

float* calcular_distancias_cublas(cublasHandle_t handle, float *d_X, float *d_D, unsigned int n, unsigned int m, dim3 tamBlock, dim3 tamGrid) {
    size_t nn_size =  n*n*sizeof(float);

    float *d_XXT;
    CUDA_CHK(cudaMalloc((void**)&d_XXT, nn_size));
    CUDA_CHK(cudaMemset(d_XXT, 0, nn_size));

    float alpha = 1.0f;
    float beta = 0.0f;

    CUBLAS_CHK(cublasSsyrk(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, n, m, &alpha, d_X, m, &beta, d_XXT, n));

    kernel_distancias_cublas<<<tamGrid, tamBlock>>>(d_XXT, d_D, n);
    CUDA_CHK(cudaGetLastError());

    cudaFree(d_XXT);

    return d_D;
}

// Verifica resultados usando cublasSaxpy y cublasSnrm2: ||D - D_cublas||_2
float verificar_resultado(cublasHandle_t handle, float *d_D_test, float *d_D_ref, unsigned int n) {
    int num_elem = n*n;
    size_t matrix_size = num_elem*sizeof(float);
    float *d_diff;

    CUDA_CHK(cudaMalloc((void**)&d_diff, matrix_size));
    CUDA_CHK(cudaMemcpy(d_diff, d_D_test, matrix_size, cudaMemcpyDeviceToDevice));

    float neg_uno = -1;
    CUBLAS_CHK(cublasSaxpy(handle, num_elem, &neg_uno, d_D_ref, 1, d_diff, 1));

    float norma = 0;
    CUBLAS_CHK(cublasSnrm2(handle, num_elem, d_diff, 1, &norma));

    cudaFree(d_diff);
    return norma;
}

int main(int argc, char *argv[]) {
    float *h_X;
    float *h_D;

    float *d_D;
    float *d_D_cublas;
    float *d_X;

    int valores_arg[5];

    if (argc != 6) {
        printf("Debe ingresar:\n");
        printf("Numero de SNP (m), numero de individuos (n), variante (1=int8, 2=int4, 3=int4 con store coalesced, 4=var. 3 con tile más grande, 5=var. 3 con tile más pequeño o 6=var. 3 con el tile más pequeño), 'test_performance_flag' (0=una ejecucion, 1=diez ejecuciones) y print_flag (0=no imprimir, 1=imprimir)\n");
        return 1;
    }

    for (int iter = 0; iter < 5; iter++) {
        int err = parse_int(argv[iter + 1], &valores_arg[iter]);
        switch (err) {
            case 1: fprintf(stderr, "El argumento %d ('%s') pasado no es un numero\n", iter + 1, argv[iter + 1]); return 1;
            case 2: fprintf(stderr, "El argumento %d ('%s') pasado tiene letras\n", iter + 1, argv[iter + 1]); return 1;
            case 3: fprintf(stderr, "El argumento %d ('%s') pasado esta fuera de rango (menor a cero)\n", iter + 1, argv[iter + 1]); return 1;
        }
    }

    unsigned int m = valores_arg[0];
    unsigned int n = valores_arg[1];
    unsigned int variante = valores_arg[2];
    unsigned int test_performance_flag = valores_arg[3];
    unsigned int print_flag = valores_arg[4];

    if ((print_flag != 0 && print_flag != 1) || (test_performance_flag != 0 && test_performance_flag != 1)) {
        fprintf(stderr, "Las flags deben ser 0 o 1\n");
        return 1;
    }

    if (variante < 1 || variante > 6) {
        fprintf(stderr, "La variante debe ser 1, 2, 3, 4, 5 o 6\n");
        return 1;
    }

    srand(time(NULL));

    printf("\nMatriz X: n=%d individuos, m=%d SNPs (variante=%d)\n", n, m, variante);

    size_t nm_size = n*m*sizeof(float);
    size_t nn_size = n*n*sizeof(float);

    h_X = (float *)malloc(nm_size);

    cublasHandle_t handle;
    CUBLAS_CHK(cublasCreate(&handle));

    CUDA_CHK(cudaMalloc((void**)&d_D, nn_size));
    CUDA_CHK(cudaMalloc((void**)&d_D_cublas, nn_size));
    CUDA_CHK(cudaMalloc((void**)&d_X, nm_size));

    dim3 tamBlock(BLOCK_SIZE_2D, BLOCK_SIZE_2D);
    dim3 tamGrid((n+BLOCK_SIZE_2D-1)/BLOCK_SIZE_2D, (n+BLOCK_SIZE_2D-1)/BLOCK_SIZE_2D);

    cudaEvent_t start, stop;
    CUDA_CHK(cudaEventCreate(&start));
    CUDA_CHK(cudaEventCreate(&stop));

    int num_runs;
    if (test_performance_flag == 1) {
        num_runs = NUM_RUNS;
    } else {
        num_runs = 1;
    }

    float tiempo_array[NUM_RUNS];
    float tiempo_ms = 0;

    for (int i = 0; i < num_runs; i++) {
        if (test_performance_flag == 1) {
            printf("\nTesting performance running %d/%d runs...\n", i + 1, num_runs);
        }

        printf("Generando matriz SNP...\n");
        generar_matriz_snp(h_X, n, m);

        CUDA_CHK(cudaMemcpy(d_X, h_X, nm_size, cudaMemcpyHostToDevice));

        CUDA_CHK(cudaEventRecord(start));

        switch (variante) {
            case 1: calcular_distancias_tensor_cores(d_X, d_D, n, m); break;
            case 2: calcular_distancias_tensor_cores_s4(d_X, d_D, n, m); break;
            case 3: calcular_distancias_tensor_cores_s4_v3(d_X, d_D, n, m); break;
            case 4: calcular_distancias_tensor_cores_s4_new_params(d_X, d_D, n, m); break;
            case 5: calcular_distancias_tensor_cores_s4_new_params_low(d_X, d_D, n, m); break;
            case 6: calcular_distancias_tensor_cores_s4_new_params_lower(d_X, d_D, n, m); break;
            default:
                fprintf(stderr, "Error: Variante invalida %d\n", variante);
                return 1;
        }

        CUDA_CHK(cudaEventRecord(stop));
        CUDA_CHK(cudaEventSynchronize(stop));
        CUDA_CHK(cudaEventElapsedTime(&tiempo_ms, start, stop));

        printf("--------------------------------\n");
        printf("Tiempo programa (ejecucion %d): %f ms\n", i + 1, tiempo_ms);
        printf("--------------------------------\n");

        // Metodo de referencia (cuBLAS) para verificar
        calcular_distancias_cublas(handle, d_X, d_D_cublas, n, m, tamBlock, tamGrid);

        float norma_diff = verificar_resultado(handle, d_D, d_D_cublas, n);
        printf("Distancia entre metodo implementado y de referencia: ||D - D_cublas||2 = %.6f \n", norma_diff);

        if (norma_diff != 0.0f) {
            printf("Diferencia detectada!!!\n");
        }

        tiempo_array[i] = tiempo_ms;
    }

    if (test_performance_flag == 1) {
        float mean = 0;
        for (int i=0; i<num_runs; i++) {
            mean += tiempo_array[i];
        }
        mean = mean/num_runs;

        float variance = 0;
        for (int i=0; i<num_runs; i++) {
            float diff = tiempo_array[i] - mean;
            variance += diff*diff;
        }
        variance = variance/num_runs;
        float stddev = sqrtf(variance);

        printf("\n--------------------------------\n");
        printf("Tiempo medio programa: %f ms\n", mean);
        printf("Desviacion estandar programa: %f ms\n", stddev);
        printf("Dimensiones: %dx%d\n", n, m);
        printf("Variante: %d\n", variante);
        printf("--------------------------------\n\n");
    }

    if (print_flag == 1) {
        h_D = (float *)malloc(nn_size);
        CUDA_CHK(cudaMemcpy(h_D, d_D, nn_size, cudaMemcpyDeviceToHost));

        printf("Arreglo de entrada (ultima ejecucion):\n");
        print_matrix(h_X, n, m);

        printf("Matriz de distancias (ultima ejecucion):\n");
        print_matrix(h_D, n, n);

        free(h_D);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    free(h_X);

    cudaFree(d_D);
    cudaFree(d_D_cublas);
    cudaFree(d_X);
    cublasDestroy(handle);

    return 0;
}
