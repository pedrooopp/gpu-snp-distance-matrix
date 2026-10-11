#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include "cuda.h"
#include <cublas_v2.h>

#define NUM_RUNS 10
#define BLOCK_SIZE 32
#define BLOCK_SIZE_1D 256 // Tamaño de bloque para elementos 1D (reducción de norma)
#define WARP_SIZE 32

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
            } else if (j==(ancho-1))
            {
                printf("%f],\n", A[i*ancho + j]);
            } else {
                printf("%f, ", A[i*ancho + j]);
            }
        }
    }
    printf("]\n");
    printf("\n");
}

void generar_matriz_snp(float *h_X, unsigned int n, unsigned int m) {

    for (int i = 0; i < n*m; ++i) {
        h_X[i] = (float)(rand() % 3);
    }

}

__global__ void codificar_bits_atomic(float *X, uint32_t *X_l, uint32_t *X_h, int n, int m) {
    int col  = blockIdx.x*blockDim.x + threadIdx.x;
    int fila = blockIdx.y*blockDim.y + threadIdx.y;

    if (fila < n && col < m) {
        uint32_t bit = 1u << (col & 31); // Segun la columna hago el shift de bits
        int palabra = col/32; // Divido entre 32
        int numPalabras = (m+31)/32;

        float x = X[fila*m+col];

        if (x == 1) {
            atomicOr(&X_l[fila*numPalabras+palabra], bit);
        } else if (x == 2) {
            atomicOr(&X_h[fila*numPalabras+palabra], bit);
        }
    }
}

// Codifico los SNP en bits pero por palabras de 32 bits, evitando op. atomicas
__global__ void codificar_bits_por_palabra(float *X, uint32_t *X_l, uint32_t *X_h, int n, int m)
{
    int row  = blockIdx.y*blockDim.y + threadIdx.y;
    int palabra = blockIdx.x*blockDim.x + threadIdx.x;

    int numPalabras = (m+31)/32;

    if (row < n && palabra < numPalabras) {
        uint32_t low = 0;
        uint32_t high = 0;

        int base_idx = palabra*32;

        // Recorro los bits de la palabra
        for (int b = 0; b < 32; b++) {
            int col = base_idx+b;
            // Aunque no es necesario si m es multiplo de 32, por las dudas se agrega este chequeo
            if (col >= m) {
                break;
            }

            float x = X[row*m+col];
            if (x == 1) { // Si el valor es 0 no hago cambios, si es 1 lo guardo en low, si es 2 en high
                low |= 1u << b;
            } else if (x == 2) {
                high |= 1u << b;
            }
        }

        X_l[row*numPalabras + palabra] = low;
        X_h[row*numPalabras + palabra] = high;
    }
}

__global__ void calc_norm_parcial(uint32_t *X_h, uint32_t *X_l, int *partial, int n, int numPalabras) {
    int row = blockIdx.y;
    int palabra = blockIdx.x*blockDim.x + threadIdx.x;

    int val = 0;
    int lane_idx = threadIdx.x % WARP_SIZE;
    int warp_idx = threadIdx.x / WARP_SIZE;

    if (row < n && palabra < numPalabras) {
        uint32_t H = X_h[row*numPalabras + palabra];
        uint32_t L = X_l[row*numPalabras + palabra];

        int ones = __popc(L & ~H); // Posiciones con valor 1
        int twos = __popc(H & ~L); // Posiciones con valor 2

        val = ones + 4*twos; // 1^2 = 1, 2^2 = 4
    }

    for (int offset = 16; offset > 0; offset=offset/2) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }

    __syncwarp();

    __shared__ int warp_sums[BLOCK_SIZE_1D/32];

    if (lane_idx == 0) {
        warp_sums[warp_idx] = val;
    }

    __syncthreads();

    if (warp_idx == 0) {

        if (lane_idx < BLOCK_SIZE_1D / 32) {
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

    __shared__ int warp_sums[BLOCK_SIZE_1D / 32];

    if (lane_idx == 0) {
        warp_sums[warp_idx] = val;
    }

    __syncthreads();

    if (warp_idx == 0) {
        if (lane_idx < BLOCK_SIZE_1D / 32) {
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

// Calcula ||x_i||^2 para cada individuo i
void calc_norma_recu(uint32_t *d_X_h, uint32_t *d_X_l, int *d_norm, int n, int numPalabras) {
    // Cantidad de sumas parciales que produce el primer kernel
    int partialCols = (numPalabras+BLOCK_SIZE_1D-1)/BLOCK_SIZE_1D;

    int *d_partial;
    CUDA_CHK(cudaMalloc(&d_partial, n*partialCols*sizeof(int)));

    dim3 block(BLOCK_SIZE_1D);
    dim3 grid(partialCols, n);

    // Sumas parciales por bloque de palabras
    calc_norm_parcial<<<grid, block>>>(d_X_h, d_X_l, d_partial, n, numPalabras);
    CUDA_CHK(cudaGetLastError());

    // Reducción recursiva hasta un único valor por individuo
    recursive_reduce(d_partial, d_norm, n, partialCols);

    CUDA_CHK(cudaGetLastError());

    CUDA_CHK(cudaFree(d_partial));
}

__global__ void calc_dist_matrix_bits(uint32_t *Lp, uint32_t *Hp, int *norm, float *D, int n, int numPalabras) {
    __shared__ uint32_t shared_Li[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ uint32_t shared_Hi[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ uint32_t shared_Lj[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ uint32_t shared_Hj[BLOCK_SIZE][BLOCK_SIZE];

    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    if (blockCol < blockRow) {
        return;
    }

    int ty = threadIdx.y;
    int tx = threadIdx.x;

    int out_i = blockRow*BLOCK_SIZE + ty;
    int out_j = blockCol*BLOCK_SIZE + tx;

    unsigned numHH = 0;
    unsigned numLL = 0;
    unsigned numHL  = 0;

    for (int k = 0; k<numPalabras; k++) {

        // Cargo un nuevo tile cada BLOCK_SIZE palabras
        if ((k % BLOCK_SIZE) == 0) {

            int kw = k + tx;

            if ((out_i < n) && (kw < numPalabras)) {
                shared_Li[ty][tx] = Lp[out_i*numPalabras + kw];
                shared_Hi[ty][tx] = Hp[out_i*numPalabras + kw];
            } else {
                shared_Li[ty][tx] = 0;
                shared_Hi[ty][tx] = 0;
            }

            int row_j = blockCol*BLOCK_SIZE + ty;

            if ((row_j < n) && (kw < numPalabras)) {
                shared_Lj[ty][tx] = Lp[row_j*numPalabras + kw];
                shared_Hj[ty][tx] = Hp[row_j*numPalabras + kw];
            } else {
                shared_Lj[ty][tx] = 0;
                shared_Hj[ty][tx] = 0;
            }

            __syncthreads();
        }

        int kk = k % BLOCK_SIZE;

        uint32_t Hi = shared_Hi[ty][kk];
        uint32_t Li = shared_Li[ty][kk];
        uint32_t Hj = shared_Hj[tx][kk];
        uint32_t Lj = shared_Lj[tx][kk];

        numHH += __popc(Hi & Hj);
        numLL += __popc(Li & Lj);
        numHL  += __popc((Hi & Lj) | (Li & Hj));

        if ((kk == BLOCK_SIZE-1) || (k == numPalabras-1)) {
            __syncthreads();
        }
    }

    if (out_i < n && out_j < n) {
        float dot = 4*numHH + numLL + 2*numHL;

        float d2 = norm[out_i] + norm[out_j] - 2*dot;
        d2 = fmaxf(d2, 0); // No pueden haber numeros negativos (errores numericos)

        float d = sqrtf(d2);

        D[out_i*n + out_j] = d;
        if (out_i != out_j) {
            D[out_j*n + out_i] = d;
        }
    }
}

float* calcular_distancias_bits_atomic(float *d_X, float *d_D, unsigned int n, unsigned int m, unsigned int variante) {
    int numPalabras = (m+31)/32;
    size_t bits_size = n*numPalabras*sizeof(uint32_t);

    uint32_t *d_X_l, *d_X_h;
    CUDA_CHK(cudaMalloc((void**)&d_X_l, bits_size));
    CUDA_CHK(cudaMalloc((void**)&d_X_h, bits_size));
    CUDA_CHK(cudaMemset(d_X_l, 0, bits_size));
    CUDA_CHK(cudaMemset(d_X_h, 0, bits_size));

    // Codificación
    dim3 blockEnc(BLOCK_SIZE, BLOCK_SIZE);

    dim3 gridEncAtomic((m+blockEnc.x-1) / blockEnc.x, (n+blockEnc.y-1) / blockEnc.y);
    codificar_bits_atomic<<<gridEncAtomic, blockEnc>>>(d_X, d_X_l, d_X_h, n, m);

    CUDA_CHK(cudaGetLastError());

    // Norma al cuadrado
    int *d_norm_int;
    CUDA_CHK(cudaMalloc((void**)&d_norm_int, n*sizeof(int)));
    calc_norma_recu(d_X_h, d_X_l, d_norm_int, n, numPalabras);

    // Matriz de distancias
    dim3 blockDist(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridDist((n+BLOCK_SIZE-1) / BLOCK_SIZE, (n+BLOCK_SIZE-1) / BLOCK_SIZE);
    calc_dist_matrix_bits<<<gridDist, blockDist>>>(d_X_l, d_X_h, d_norm_int, d_D, n, numPalabras);
    CUDA_CHK(cudaGetLastError());

    CUDA_CHK(cudaFree(d_X_l));
    CUDA_CHK(cudaFree(d_X_h));
    CUDA_CHK(cudaFree(d_norm_int));

    return d_D;
}

float* calcular_distancias_bits_sin_atomic(float *d_X, float *d_D, unsigned int n, unsigned int m, unsigned int variante) {
    int numPalabras = (m+31)/32;
    size_t bits_size = n*numPalabras*sizeof(uint32_t);

    uint32_t *d_X_l, *d_X_h;
    CUDA_CHK(cudaMalloc((void**)&d_X_l, bits_size));
    CUDA_CHK(cudaMalloc((void**)&d_X_h, bits_size));
    CUDA_CHK(cudaMemset(d_X_l, 0, bits_size));
    CUDA_CHK(cudaMemset(d_X_h, 0, bits_size));

    // Codificación
    dim3 blockEnc(BLOCK_SIZE, BLOCK_SIZE);

    dim3 gridEnc((numPalabras+blockEnc.x-1) / blockEnc.x, (n+blockEnc.y-1) / blockEnc.y);
    codificar_bits_por_palabra<<<gridEnc, blockEnc>>>(d_X, d_X_l, d_X_h, n, m);
        
    CUDA_CHK(cudaGetLastError());

    // Norma al cuadrado
    int *d_norm_int;
    CUDA_CHK(cudaMalloc((void**)&d_norm_int, n*sizeof(int)));
    calc_norma_recu(d_X_h, d_X_l, d_norm_int, n, numPalabras);

    // Matriz de distancias
    dim3 blockDist(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridDist((n+BLOCK_SIZE-1) / BLOCK_SIZE, (n+BLOCK_SIZE-1) / BLOCK_SIZE);
    calc_dist_matrix_bits<<<gridDist, blockDist>>>(d_X_l, d_X_h, d_norm_int, d_D, n, numPalabras);
    CUDA_CHK(cudaGetLastError());

    CUDA_CHK(cudaFree(d_X_l));
    CUDA_CHK(cudaFree(d_X_h));
    CUDA_CHK(cudaFree(d_norm_int));

    return d_D;
}

#define MASCARA_LOW  0x55555555u
#define MASCARA_HIGH 0xAAAAAAAAu

// Agrupo 16 SNP consecutivos
__global__ void codificar_bits2(float *X, uint32_t *X_p, int n, int m) {
    int row  = blockIdx.y*blockDim.y + threadIdx.y;
    int palabra = blockIdx.x*blockDim.x + threadIdx.x;

    int numPalabras = (m+15)/16;

    if (row < n && palabra < numPalabras) {
        int base_idx = palabra*16;
        uint32_t packed = 0;

        for (int b = 0; b < 16; b++) {
            int col = base_idx + b;
            if (col < m) {
                float x = X[row*m + col];
                uint32_t bits = 0;
                if (x == 1.0f) {
                    bits = 1u;
                } else if (x == 2.0f) {
                    bits = 2u;
                }
                packed |= bits << (2*b);
            }
        }
        X_p[row*numPalabras + palabra] = packed;
    }
}

// Suma parcial de x_ik^2
__global__ void calc_norm_bits2_parcial(uint32_t *Xp, int *partial, int n, int numPalabras) {
    int row = blockIdx.y;
    int palabra = blockIdx.x*blockDim.x + threadIdx.x;

    int val = 0;

    if (row < n && palabra < numPalabras) {
        uint32_t W = Xp[row*numPalabras + palabra];

        uint32_t L = W & MASCARA_LOW;
        uint32_t H = (W & MASCARA_HIGH) >> 1;

        int ones = __popc(L & ~H); // Posiciones con valor 1
        int twos = __popc(H & ~L); // Posiciones con valor 2

        val = ones + 4*twos; // 1^2 = 1, 2^2 = 4
    }

    __shared__ int shared_data[BLOCK_SIZE];

    shared_data[threadIdx.x] = val;
    __syncthreads();

    for (int s = BLOCK_SIZE / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x + s];
        }

        __syncthreads();
    }

    if (threadIdx.x == 0) {
        partial[row*gridDim.x + blockIdx.x] = shared_data[0];
    }
}

// Calcula ||x_i||^2 
void calc_norma_bits2(uint32_t *d_Xp, int *d_norm, int n, int numPalabras) {
    int partialCols = (numPalabras + BLOCK_SIZE - 1)/BLOCK_SIZE;

    int *d_partial;
    CUDA_CHK(cudaMalloc(&d_partial, n*partialCols*sizeof(int)));

    dim3 block(BLOCK_SIZE);
    dim3 grid(partialCols, n);

    calc_norm_bits2_parcial<<<grid, block>>>(d_Xp, d_partial, n, numPalabras);
    CUDA_CHK(cudaGetLastError());

    recursive_reduce(d_partial, d_norm, n, partialCols);

    CUDA_CHK(cudaGetLastError());
    CUDA_CHK(cudaFree(d_partial));
}

__global__ void calc_dist_matrix_bits2(uint32_t *Xp, int *norm, float *D, int n, int numPalabras) {
    __shared__ uint32_t shared_Xi[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ uint32_t shared_Xj[BLOCK_SIZE][BLOCK_SIZE];

    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    if (blockCol < blockRow) {
        return;
    }

    int ty = threadIdx.y;
    int tx = threadIdx.x;

    int out_i = blockRow*BLOCK_SIZE + ty;
    int out_j = blockCol*BLOCK_SIZE + tx;

    unsigned numHH = 0;
    unsigned numLL = 0;
    unsigned numHL = 0;

    for (int k = 0; k < numPalabras; k++) {

        if ((k % BLOCK_SIZE) == 0) {

            int kw = k + tx;

            if ((out_i < n) && (kw < numPalabras)) {
                shared_Xi[ty][tx] = Xp[out_i*numPalabras + kw];
            } else {
                shared_Xi[ty][tx] = 0;
            }

            int row_j = blockCol*BLOCK_SIZE + ty;

            if ((row_j < n) && (kw < numPalabras)) {
                shared_Xj[ty][tx] = Xp[row_j*numPalabras + kw];
            } else {
                shared_Xj[ty][tx] = 0;
            }

            __syncthreads();
        }

        int kk = k % BLOCK_SIZE;

        uint32_t Wi = shared_Xi[ty][kk];
        uint32_t Wj = shared_Xj[tx][kk];

        // Derivo low/high con mascaras
        uint32_t Li = Wi & MASCARA_LOW;
        uint32_t Hi = (Wi & MASCARA_HIGH) >> 1;
        uint32_t Lj = Wj & MASCARA_LOW;
        uint32_t Hj = (Wj & MASCARA_HIGH) >> 1;

        numHH += __popc(Hi & Hj);
        numLL += __popc(Li & Lj);
        numHL += __popc((Li & Hj) | (Hi & Lj));

        if ((kk == BLOCK_SIZE-1) || (k == numPalabras-1)) {
            __syncthreads();
        }
    }

    if (out_i < n && out_j < n) {
        float dot = 4*numHH + numLL + 2*numHL;

        float d2 = norm[out_i] + norm[out_j] - 2*dot;
        d2 = fmaxf(d2, 0);

        float d = sqrtf(d2);

        D[out_i*n + out_j] = d;
        if (out_i != out_j) {
            D[out_j*n + out_i] = d;
        }
    }
}

float* calcular_distancias_bits2(float *d_X, float *d_D, unsigned int n, unsigned int m) {
    int numPalabras = (m+15)/16;
    size_t bits_size = n*numPalabras*sizeof(uint32_t);

    uint32_t *d_Xp;
    CUDA_CHK(cudaMalloc((void**)&d_Xp, bits_size));
    CUDA_CHK(cudaMemset(d_Xp, 0, bits_size));

    dim3 blockEnc(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridEnc((numPalabras+blockEnc.x-1)/blockEnc.x, (n+blockEnc.y-1)/blockEnc.y);
    codificar_bits2<<<gridEnc, blockEnc>>>(d_X, d_Xp, n, m);
    CUDA_CHK(cudaGetLastError());

    int *d_norm_int;
    CUDA_CHK(cudaMalloc((void**)&d_norm_int, n*sizeof(int)));
    calc_norma_bits2(d_Xp, d_norm_int, n, numPalabras);

    dim3 blockDist(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridDist((n+BLOCK_SIZE-1)/BLOCK_SIZE, (n+BLOCK_SIZE-1)/BLOCK_SIZE);
    calc_dist_matrix_bits2<<<gridDist, blockDist>>>(d_Xp, d_norm_int, d_D, n, numPalabras);
    CUDA_CHK(cudaGetLastError());

    CUDA_CHK(cudaFree(d_Xp));
    CUDA_CHK(cudaFree(d_norm_int));

    return d_D;
}

#define MASCARA_LOW_64  0x5555555555555555ULL
#define MASCARA_HIGH_64 0xAAAAAAAAAAAAAAAAULL

__global__ void codificar_bits2_64(float *X, uint64_t *X_p, int n, int m) {
    int row  = blockIdx.y*blockDim.y + threadIdx.y;
    int palabra = blockIdx.x*blockDim.x + threadIdx.x;

    int numPalabras = (m+31)/32;

    if ((row < n) && (palabra < numPalabras)) {
        int base_idx = palabra*32;
        uint64_t packed = 0;

        for (int b = 0; b < 32; b++) {
            int col = base_idx + b;
            if (col < m) {
                float x = X[row*m + col];
                uint64_t bits = 0;
                if (x == 1) {
                    bits = 1ULL; // 64 bits
                } else if (x == 2) {
                    bits = 2ULL; // 64 bits
                }
                packed |= bits << (2*b);
            }
        }

        X_p[row*numPalabras + palabra] = packed;
    }
}

__global__ void calc_norm_bits2_64_parcial(uint64_t *Xp, int *partial, int n, int numPalabras) {
    int row = blockIdx.y;
    int palabra = blockIdx.x*blockDim.x + threadIdx.x;

    int val = 0;

    if (row < n && palabra < numPalabras) {
        uint64_t W = Xp[row*numPalabras + palabra];

        uint64_t L = W & MASCARA_LOW_64;
        uint64_t H = (W & MASCARA_HIGH_64) >> 1;

        int ones = __popcll(L & ~H);
        int twos = __popcll(H & ~L);

        val = ones + 4*twos;
    }

    __shared__ int shared_data[BLOCK_SIZE];

    shared_data[threadIdx.x] = val;
    __syncthreads();

    for (int s = BLOCK_SIZE/2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            shared_data[threadIdx.x] += shared_data[threadIdx.x+s];   
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        partial[row*gridDim.x + blockIdx.x] = shared_data[0];
    }
}

void calc_norma_bits2_64(uint64_t *d_Xp, int *d_norm, int n, int numPalabras) {
    int partialCols = (numPalabras+BLOCK_SIZE-1)/BLOCK_SIZE;

    int *d_partial;
    CUDA_CHK(cudaMalloc(&d_partial, n*partialCols*sizeof(int)));

    dim3 block(BLOCK_SIZE);
    dim3 grid(partialCols, n);

    calc_norm_bits2_64_parcial<<<grid, block>>>(d_Xp, d_partial, n, numPalabras);
    CUDA_CHK(cudaGetLastError());

    recursive_reduce(d_partial, d_norm, n, partialCols);

    CUDA_CHK(cudaGetLastError());
    CUDA_CHK(cudaFree(d_partial));
}

__global__ void calc_dist_matrix_bits2_64(uint64_t *Xp, int *norm, float *D, int n, int numPalabras) {
    __shared__ uint64_t shared_Xi[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ uint64_t shared_Xj[BLOCK_SIZE][BLOCK_SIZE];

    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    if (blockCol < blockRow) {
        return;
    }

    int ty = threadIdx.y;
    int tx = threadIdx.x;

    int out_i = blockRow*BLOCK_SIZE + ty;
    int out_j = blockCol*BLOCK_SIZE + tx;

    unsigned numHH = 0;
    unsigned numLL = 0;
    unsigned numHL = 0;

    for (int k = 0; k<numPalabras; k++) {

        if ((k % BLOCK_SIZE) == 0) {
            int kw = k + tx;

            if ((out_i < n) && (kw < numPalabras)) {
                shared_Xi[ty][tx] = Xp[out_i*numPalabras + kw];
            } else {
                shared_Xi[ty][tx] = 0;
            }

            int row_j = blockCol*BLOCK_SIZE + ty;

            if ((row_j < n) && (kw < numPalabras)) {
                shared_Xj[ty][tx] = Xp[row_j*numPalabras + kw];
            } else {
                shared_Xj[ty][tx] = 0;
            }

            __syncthreads();
        }

        int kk = k % BLOCK_SIZE;

        uint64_t Wi = shared_Xi[ty][kk];
        uint64_t Wj = shared_Xj[tx][kk];

        uint64_t Li = Wi & MASCARA_LOW_64;
        uint64_t Hi = (Wi & MASCARA_HIGH_64) >> 1;
        uint64_t Lj = Wj & MASCARA_LOW_64;
        uint64_t Hj = (Wj & MASCARA_HIGH_64) >> 1;

        numHH += __popcll(Hi & Hj);
        numLL += __popcll(Li & Lj);
        numHL += __popcll((Li & Hj) | (Hi & Lj));

        if ((kk == BLOCK_SIZE-1) || (k == numPalabras-1)) {
            __syncthreads();
        }
    }

    if ((out_i < n) && (out_j < n)) {
        float dot = 4*numHH + numLL + 2*numHL;

        float d2 = norm[out_i] + norm[out_j] - 2*dot;
        d2 = fmaxf(d2, 0);

        float d = sqrtf(d2);

        D[out_i*n + out_j] = d;
        if (out_i != out_j) {
            D[out_j*n + out_i] = d;
        }
    }
}

float* calcular_distancias_bits2_64(float *d_X, float *d_D, unsigned int n, unsigned int m) {
    int numPalabras = (m + 31) / 32;
    size_t bits_size = n*numPalabras*sizeof(uint64_t);

    uint64_t *d_Xp;
    CUDA_CHK(cudaMalloc((void**)&d_Xp, bits_size));
    CUDA_CHK(cudaMemset(d_Xp, 0, bits_size));

    dim3 blockEnc(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridEnc((numPalabras+blockEnc.x-1) / blockEnc.x, (n+blockEnc.y-1) / blockEnc.y);
    codificar_bits2_64<<<gridEnc, blockEnc>>>(d_X, d_Xp, n, m);
    CUDA_CHK(cudaGetLastError());

    int *d_norm_int;
    CUDA_CHK(cudaMalloc((void**)&d_norm_int, n*sizeof(int)));
    calc_norma_bits2_64(d_Xp, d_norm_int, n, numPalabras);

    dim3 blockDist(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridDist((n+BLOCK_SIZE-1) / BLOCK_SIZE, (n+BLOCK_SIZE-1) / BLOCK_SIZE);
    calc_dist_matrix_bits2_64<<<gridDist, blockDist>>>(d_Xp, d_norm_int, d_D, n, numPalabras);
    CUDA_CHK(cudaGetLastError());

    CUDA_CHK(cudaFree(d_Xp));
    CUDA_CHK(cudaFree(d_norm_int));

    return d_D;
}

__global__ void calc_dist_matrix_bits2_64_padded(uint64_t *Xp, int *norm, float *D, int n, int numPalabras) {
    __shared__ uint64_t shared_Xi[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ uint64_t shared_Xj[BLOCK_SIZE][BLOCK_SIZE+1]; // +1 columna de padding

    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    if (blockCol < blockRow) {
        return;
    }

    int ty = threadIdx.y;
    int tx = threadIdx.x;

    int out_i = blockRow*BLOCK_SIZE + ty;
    int out_j = blockCol*BLOCK_SIZE + tx;

    unsigned numHH = 0;
    unsigned numLL = 0;
    unsigned numHL = 0;

    for (int k = 0; k < numPalabras; k++) {

        if ((k % BLOCK_SIZE) == 0) {

            int kw = k + tx;

            if ((out_i < n) && (kw < numPalabras)) {
                shared_Xi[ty][tx] = Xp[out_i*numPalabras + kw];
            } else {
                shared_Xi[ty][tx] = 0;
            }

            int row_j = blockCol*BLOCK_SIZE + ty;

            if ((row_j < n) && (kw < numPalabras)) {
                shared_Xj[ty][tx] = Xp[row_j*numPalabras + kw];
            } else {
                shared_Xj[ty][tx] = 0;
            }

            __syncthreads();
        }

        int kk = k % BLOCK_SIZE;

        uint64_t Wi = shared_Xi[ty][kk];
        uint64_t Wj = shared_Xj[tx][kk];

        uint64_t Li = Wi & MASCARA_LOW_64;
        uint64_t Hi = (Wi & MASCARA_HIGH_64) >> 1;
        uint64_t Lj = Wj & MASCARA_LOW_64;
        uint64_t Hj = (Wj & MASCARA_HIGH_64) >> 1;

        numHH += __popcll(Hi & Hj);
        numLL += __popcll(Li & Lj);
        numHL += __popcll((Li & Hj) | (Hi & Lj));

        if ((kk == BLOCK_SIZE - 1) || (k == numPalabras - 1)) {
            __syncthreads();
        }
    }

    if (out_i < n && out_j < n) {
        float dot = 4*numHH + numLL + 2*numHL;

        float d2 = norm[out_i] + norm[out_j] - 2*dot;
        d2 = fmaxf(d2, 0);

        float d = sqrtf(d2);

        D[out_i*n + out_j] = d;
        if (out_i != out_j) {
            D[out_j*n + out_i] = d;
        }
    }
}

float* calcular_distancias_bits2_64_padded(float *d_X, float *d_D, unsigned int n, unsigned int m) {
    int numPalabras = (m+31)/32;
    size_t bits_size = n*numPalabras*sizeof(uint64_t);

    uint64_t *d_Xp;
    CUDA_CHK(cudaMalloc((void**)&d_Xp, bits_size));
    CUDA_CHK(cudaMemset(d_Xp, 0, bits_size));

    dim3 blockEnc(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridEnc((numPalabras+blockEnc.x-1) / blockEnc.x, (n+blockEnc.y-1) / blockEnc.y);
    codificar_bits2_64<<<gridEnc, blockEnc>>>(d_X, d_Xp, n, m);

    CUDA_CHK(cudaGetLastError());

    int *d_norm_int;
    CUDA_CHK(cudaMalloc((void**)&d_norm_int, n*sizeof(int)));
    calc_norma_bits2_64(d_Xp, d_norm_int, n, numPalabras);

    dim3 blockDist(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridDist((n+BLOCK_SIZE-1) / BLOCK_SIZE, (n+BLOCK_SIZE-1) / BLOCK_SIZE);
    calc_dist_matrix_bits2_64_padded<<<gridDist, blockDist>>>(d_Xp, d_norm_int, d_D, n, numPalabras);
    CUDA_CHK(cudaGetLastError());

    CUDA_CHK(cudaFree(d_Xp));
    CUDA_CHK(cudaFree(d_norm_int));

    return d_D;
}

__global__ void codificar_bits2_64_coalesced(float *X, uint64_t *X_p, int n, int m) {
    __shared__ float tile[BLOCK_SIZE][32]; 

    int row = blockIdx.y*BLOCK_SIZE + threadIdx.y;
    int palabraCol = blockIdx.x; 
    int col = palabraCol*32 + threadIdx.x;

    int numPalabras = (m+31)/32;
    if (row < n && col < m) {
        tile[threadIdx.y][threadIdx.x] = X[row*m+col];
    } else {
        tile[threadIdx.y][threadIdx.x] = 0;
    }

    __syncthreads();

    if ((threadIdx.x == 0) && (row < n) && (palabraCol < numPalabras)) {
        uint64_t packed = 0;

        for (int b = 0; b < 32; b++) {
            float x = tile[threadIdx.y][b];
            uint64_t bits = 0;
            if (x == 1) {
                bits = 1ULL; // 64 bits
            } else if (x == 2) {
                bits = 2ULL; // 64 bits
            }
            packed |= bits << (2*b);
        }

        X_p[row*numPalabras+palabraCol] = packed;
    }
}

float* calcular_distancias_bits2_64_coalesced(float *d_X, float *d_D, unsigned int n, unsigned int m) {
    int numPalabras = (m+31)/32;
    size_t bits_size = n*numPalabras*sizeof(uint64_t);

    uint64_t *d_Xp;
    CUDA_CHK(cudaMalloc((void**)&d_Xp, bits_size));
    CUDA_CHK(cudaMemset(d_Xp, 0, bits_size));

    dim3 blockEnc(32, BLOCK_SIZE);
    dim3 gridEnc(numPalabras, (n+BLOCK_SIZE-1) / BLOCK_SIZE);
    codificar_bits2_64_coalesced<<<gridEnc, blockEnc>>>(d_X, d_Xp, n, m);
    CUDA_CHK(cudaGetLastError());

    int *d_norm_int;
    CUDA_CHK(cudaMalloc((void**)&d_norm_int, n*sizeof(int)));
    calc_norma_bits2_64(d_Xp, d_norm_int, n, numPalabras);

    dim3 blockDist(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridDist((n+BLOCK_SIZE-1) / BLOCK_SIZE, (n+BLOCK_SIZE-1) / BLOCK_SIZE);
    calc_dist_matrix_bits2_64_padded<<<gridDist, blockDist>>>(d_Xp, d_norm_int, d_D, n, numPalabras);

    CUDA_CHK(cudaGetLastError());

    CUDA_CHK(cudaFree(d_Xp));
    CUDA_CHK(cudaFree(d_norm_int));

    return d_D;
}

__global__ void kernel_distancias_cublas(float* buffer_syrk, float* D, unsigned int n) {
    int i = blockIdx.y*blockDim.y+threadIdx.y;
    int j = blockIdx.x*blockDim.x+threadIdx.x;

    // Matriz simetrica, solo procesamos la parte superior
    if (i < n && j < n && i <= j) {
        float XXij = buffer_syrk[i+j*n]; // x_i.x_j
        float Nii = buffer_syrk[i+i*n]; // ||x_i||^2
        float Njj = buffer_syrk[j+j*n]; // ||x_j||^2

        float d2 = Nii+Njj-2*XXij;
        float d = sqrtf(fmaxf(d2, 0.0f)); // Evita hacer raiz cuadrada de un numero negativo por error de precisión

        D[i*n+j] = d;
        if (i != j) {
            D[j*n+i] = d;
        }
    }
}

float* calcular_distancias_cublas(cublasHandle_t handle, float *d_X, float *d_D, unsigned int n, unsigned int m, dim3 tamBlock, dim3 tamGrid) {
    size_t nn_size = n*n*sizeof(float);

    float *d_XXT;
    CUDA_CHK(cudaMalloc((void**)&d_XXT, nn_size));
    CUDA_CHK(cudaMemset(d_XXT, 0, nn_size));  // Inicializo todo en cero

    float alpha = 1.0f;
    float beta = 0.0f;

    CUBLAS_CHK(cublasSsyrk(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, n, m, &alpha, d_X, m, &beta, d_XXT, n));

    kernel_distancias_cublas<<<tamGrid, tamBlock>>>(d_XXT, d_D, n);

    CUDA_CHK(cudaGetLastError());

    cudaFree(d_XXT);

    return d_D;
}

// Verifica resultados de las distancias usando cublasSaxpy y cublasSnrm2
float verificar_resultado(cublasHandle_t handle, float *d_D_test, float *d_D_ref, unsigned int n) {
    int num_elem = n*n;
    size_t matrix_size = num_elem*sizeof(float);
    float* d_diff;

    CUDA_CHK(cudaMalloc((void**)&d_diff, matrix_size));
    CUDA_CHK(cudaMemcpy(d_diff, d_D_test, matrix_size, cudaMemcpyDeviceToDevice));

    float neg_uno = -1;
    CUBLAS_CHK(cublasSaxpy(handle, num_elem, &neg_uno, d_D_ref, 1, d_diff, 1)); // d_diff = d_diff + (-1)*d_D_ref = D_test - D_ref

    float norma = 0;
    CUBLAS_CHK(cublasSnrm2(handle, num_elem, d_diff, 1, &norma));

    cudaFree(d_diff);
    return norma;
}

int main(int argc, char *argv[]) {
    float *h_X;
    float *h_D;

    float *d_D; // Resultado
    float *d_D_cublas; // Resultado de referencia (CUBLAS)

    float *d_X;

    int valores_arg[5];

    if (argc != 6) {
        printf("Debe ingresar:\n");
        printf("Numero de SNP (m), numero de individuos (n), variante (1=con atomicOr, 2=sin atomicOr, 3=bits intercalados con 32 bits, 4=intercalados con 64 bits, 5=padding, 6=carga coalasced), 'test_performance_flag' (0=una ejecución, 1=diez ejecuciones) y print_flag (0=no imprimir, 1=imprimir)\n");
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

    // Asignación de variables
    unsigned int m = valores_arg[0];
    unsigned int n = valores_arg[1];
    unsigned int variante = valores_arg[2];
    unsigned int test_performance_flag = valores_arg[3];
    unsigned int print_flag = valores_arg[4];

    // Validación flag
    if ((print_flag != 0 && print_flag != 1) || (test_performance_flag != 0 && test_performance_flag != 1)) {
        fprintf(stderr, "Las flags deben ser 0 o 1\n");
        return 1;
    }

    if (variante < 1 || variante > 6) {
        fprintf(stderr, "La variante debe ser 1, 2, 3, 4, 5 o 6\n");
        return 1;
    }

    srand(time(NULL));

    printf("\nMatriz X: n=%d individuos, m=%d SNPs\n", n, m);

    size_t nm_size = n*m*sizeof(float);
    size_t nn_size = n*n*sizeof(float);

    h_X = (float *)malloc(nm_size);

    cublasHandle_t handle;
    CUBLAS_CHK(cublasCreate(&handle));

    CUDA_CHK(cudaMalloc((void**)&d_D, nn_size));
    CUDA_CHK(cudaMalloc((void**)&d_D_cublas, nn_size));
    CUDA_CHK(cudaMalloc((void**)&d_X, nm_size));

    dim3 tamBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 tamGrid((n+BLOCK_SIZE-1) / BLOCK_SIZE, (n+BLOCK_SIZE-1) / BLOCK_SIZE);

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
    float tiempo_ms = 0.0f;

    for (int i = 0; i < num_runs; i++) {
        if (test_performance_flag == 1) {
            printf("\nTesting performance running %d/%d runs...\n", i+1, num_runs);
        }

        printf("Generando matriz SNP...\n");
        generar_matriz_snp(h_X, n, m);

        CUDA_CHK(cudaMemcpy(d_X, h_X, nm_size, cudaMemcpyHostToDevice));

        CUDA_CHK(cudaEventRecord(start));

        switch (variante) {
            case 1: calcular_distancias_bits_atomic(d_X, d_D, n, m, variante); break; // dos arreglos low/high
            case 2: calcular_distancias_bits_sin_atomic(d_X, d_D, n, m, variante); break; // dos arreglos low/high
            case 3: calcular_distancias_bits2(d_X, d_D, n, m); break; // 2 bits intercalados en un unico arreglo
            case 4: calcular_distancias_bits2_64(d_X, d_D, n, m); break; // variante 3 con 64 bits
            case 5: calcular_distancias_bits2_64_padded(d_X, d_D, n, m); break; // variante 4 + shared memory con padding
            case 6: calcular_distancias_bits2_64_coalesced(d_X, d_D, n, m); break; // variante 5 + codificacion coalesced
            default:
            fprintf(stderr, "Error: Variante invalida %d\n", variante); break;
        }

        CUDA_CHK(cudaEventRecord(stop));
        CUDA_CHK(cudaEventSynchronize(stop));
        CUDA_CHK(cudaEventElapsedTime(&tiempo_ms, start, stop));

        printf("--------------------------------\n");
        printf("Tiempo programa (ejecución %d): %f ms\n", i+1, tiempo_ms);
        printf("--------------------------------\n");

        // Método de referencia (CUBLAS) para verificar
        calcular_distancias_cublas(handle, d_X, d_D_cublas, n, m, tamBlock, tamGrid);

        float norma_diff = verificar_resultado(handle, d_D, d_D_cublas, n);
        printf("Distancia entre metodo implementado y de referencia: ||D_bits - D_cublas||2 = %.6f \n", norma_diff); // Esto tendria que ser cero

        if (norma_diff != 0.0f) {
            printf("Diferencia detectada!!!\n");
        }
        tiempo_array[i] = tiempo_ms;
    }

    if (test_performance_flag == 1) {
        float mean = 0;
        for (int i = 0; i < num_runs; i++) {
            mean += tiempo_array[i];
        }
        mean = mean/num_runs;

        float variance = 0;
        for (int i = 0; i < num_runs; i++) {
            float diff = tiempo_array[i]-mean;
            variance += diff*diff;
        }
        variance = variance/num_runs;

        float stddev = sqrtf(variance);

        printf("\n--------------------------------\n");
        printf("Tiempo medio programa: %f ms\n", mean);
        printf("Desviación estandar programa: %f ms\n", stddev);
        printf("Dimensiones: %dx%d\n", n, m);
        printf("Variante: %d\n", variante);
        printf("--------------------------------\n\n");
    }

    if (print_flag==1) {
        h_D = (float *)malloc(nn_size);
        CUDA_CHK(cudaMemcpy(h_D, d_D, nn_size, cudaMemcpyDeviceToHost));

        if (test_performance_flag == 1) {
            printf("\nArreglo de entrada (última ejecución):\n");
        } else {
            printf("\nArreglo de entrada:\n");
        }
        print_matrix(h_X, n, m);

        if (test_performance_flag == 1) {
            printf("Matriz de distancias(última ejecución):\n");
        } else {
            printf("Matriz de distancias:\n");
        }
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
