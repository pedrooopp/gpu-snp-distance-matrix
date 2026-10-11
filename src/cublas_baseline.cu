#include <stdio.h>
#include <stdlib.h>
#include "cuda.h"
#include <cublas_v2.h>

#define NUM_RUNS 10
#define BLOCK_WIDTH 32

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

int parse_int(const char *str, int *valor_arg) {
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

    for (int i = 0; i < n * m; ++i) {
        h_X[i] = (float)(rand() % 3);
    }

}

__global__ void kernel_distancias(float* buffer_syrk, float* D, unsigned int n) {
    int i = blockIdx.y*blockDim.y+threadIdx.y;
    int j = blockIdx.x*blockDim.x+threadIdx.x;

    // Matriz simetrica, solo procesamos la parte superior
    if (i < n && j < n && i <= j) {
        float XXij = buffer_syrk[i+j*n]; // x_i.x_j
        float Nii = buffer_syrk[i+i*n]; // ||x_i||^2
        float Njj = buffer_syrk[j+j*n]; // ||x_j||^2

        float d2 = Nii+Njj-2*XXij;
        float d = sqrtf(fmaxf(d2, 0.0f)); // Evita hacer raiz cuardada de cero debido a simple precisión
        
        D[i*n+j] = d; // Evita hacer raiz cuardada de cero debido a simple precisión
        if (i != j) {
            D[j*n+i] = d;
        }
    }
}

float* calcular_distancias_cublas(cublasHandle_t handle, float *d_X, float *d_XXT, float *d_D, unsigned int n, unsigned int m) {

    // Configuración de las dimensiones de la ejecución
	dim3 tamBlock(BLOCK_WIDTH,BLOCK_WIDTH,1); //Dimensión de los bloques
	dim3 tamGrid((n+tamBlock.x-1)/tamBlock.x, (n+tamBlock.y-1)/tamBlock.y); //Dimensión del grid

    float alpha = 1.0f;
    float beta = 0.0f;
    CUBLAS_CHK(cublasSsyrk(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, n, m, &alpha, d_X, m, &beta, d_XXT, n));

    kernel_distancias<<<tamGrid, tamBlock>>>(d_XXT, d_D, n);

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
    // d_diff = d_diff + (-1)*d_D_ref = D_test - D_ref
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

    float *d_X;
    float *d_XXT;

    int valores_arg[4];

    if (argc != 5) {
        printf("Debe ingresar:\n");
        printf("Numero de SNP (m), numero de individuos (n), 'test_performance_flag' (0=una ejecución, 1=diez ejecuciones) y print_flag (0=no imprimir, 1=imprimir)\n");
         return 1;
    }

    for (int iter = 0; iter < 4; iter++) {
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
    unsigned int test_performance_flag = valores_arg[2];
    unsigned int print_flag = valores_arg[3];

    // Validación flag
    if ((print_flag != 0 && print_flag != 1) || (test_performance_flag != 0 && test_performance_flag != 1)) {
        fprintf(stderr, "Las flags deben ser 0 o 1\n");
        return 1;
    }

    //srand(time(NULL));
    srand(42);

    printf("Matriz X: n=%d individuos, m=%d SNPs\n", n, m);

    size_t nm_size = n*m*sizeof(float);
    size_t nn_size = n*n*sizeof(float);
    
    h_X = (float *)malloc(nm_size);

    CUDA_CHK(cudaMalloc((void**)&d_X, nm_size));
    CUDA_CHK(cudaMalloc((void**)&d_XXT, nn_size));
    CUDA_CHK(cudaMalloc((void**)&d_D, nn_size));

    cublasHandle_t handle;
    CUBLAS_CHK(cublasCreate(&handle));

    float tiempo_ms;
    cudaEvent_t start, stop;

    printf("Generando matriz SNP...\n");
    generar_matriz_snp(h_X, n, m);

    if (test_performance_flag == 1) {
        float tiempo_array[NUM_RUNS];
        for (int i = 0; i < NUM_RUNS; i++) {
            printf("Testing performance running %d/%d runs...\n", i+1, NUM_RUNS);

            CUDA_CHK(cudaMemset(d_XXT, 0, nn_size));  // Inicializo todo en cero

            printf("Generando matriz SNP...\n");
            generar_matriz_snp(h_X, n, m);

            CUDA_CHK(cudaMemcpy(d_X, h_X, nm_size, cudaMemcpyHostToDevice));

            CUDA_CHK(cudaEventCreate(&start));
            CUDA_CHK(cudaEventCreate(&stop));

            CUDA_CHK (cudaEventRecord(start));

            d_D = calcular_distancias_cublas(handle, d_X, d_XXT, d_D, n, m);

            // Termino de medir el tiempo
            CUDA_CHK(cudaEventRecord(stop));
            CUDA_CHK(cudaEventSynchronize(stop));

            CUDA_CHK(cudaGetLastError());

            CUDA_CHK(cudaEventElapsedTime(&tiempo_ms, start, stop)) 
            CUDA_CHK(cudaEventDestroy(start));
            CUDA_CHK(cudaEventDestroy(stop));

            printf("--------------------------------\n");
            printf("Tiempo programa benchmark (ejecución %d): %f ms\n", i+1, tiempo_ms);
            printf("--------------------------------\n\n");

            tiempo_array[i] = tiempo_ms;
        }
        
        float mean = 0;
        for (int i = 0; i < NUM_RUNS; i++) {
            mean += tiempo_array[i];
        }
        mean = mean/NUM_RUNS;

        float variance = 0;
        for (int i = 0; i < NUM_RUNS; i++) {
            float diff = tiempo_array[i]-mean;
            variance += diff*diff;
        }
        variance = variance/NUM_RUNS;

        float stddev = sqrtf(variance);

        printf("--------------------------------\n");
        printf("Tiempo medio programa: %f ms\n", mean);
        printf("Desviación estandar programa: %f ms\n", stddev);
        printf("Dimensiones: %dx%d\n", n, m);
        printf("--------------------------------\n\n");
    } else {
        CUDA_CHK(cudaMemset(d_XXT, 0, nn_size));  // Inicializo todo en cero

        cudaMemcpy(d_X, h_X, nm_size, cudaMemcpyHostToDevice);

        CUDA_CHK(cudaEventCreate(&start));
        CUDA_CHK(cudaEventCreate(&stop));

        CUDA_CHK (cudaEventRecord(start));

        d_D = calcular_distancias_cublas(handle, d_X, d_XXT, d_D, n, m);

        // Termino de medir el tiempo
        CUDA_CHK(cudaEventRecord(stop));
        CUDA_CHK(cudaEventSynchronize(stop));

        CUDA_CHK(cudaGetLastError());

        CUDA_CHK(cudaEventElapsedTime(&tiempo_ms, start, stop)) 
        CUDA_CHK(cudaEventDestroy(start));
        CUDA_CHK(cudaEventDestroy(stop));

        printf("--------------------------------\n");
        printf("Tiempo programa: %f ms\n", tiempo_ms);
        printf("--------------------------------\n\n");
    }

    float norma_diff = verificar_resultado(handle, d_D, d_D, n);
    printf("||D_cublas - D_cublas||2 = %.6f \n", norma_diff); // Esto tendria que ser cero

    size_t dis_matrix_size = n*n*sizeof(float);
    h_D = (float *)malloc(dis_matrix_size);

    CUDA_CHK(cudaMemcpy(h_D, d_D, dis_matrix_size, cudaMemcpyDeviceToHost));

    if (print_flag==1) {
        printf("\nArreglo de entrada:\n");
        print_matrix(h_X, n, m);

        printf("Matriz de distancias:\n");
        print_matrix(h_D, n, n);
    }

    free(h_X);
    free(h_D);

    cudaFree(d_D);
    cudaFree(d_X);
    cudaFree(d_XXT);
    cublasDestroy(handle);

    return 0;
}