#include <stdio.h>
#include "../utils/common.cuh"

__global__ void vectorAdd(const float *A, const float *B, float *C, int elements)
{
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < elements) {
        C[i] = A[i] + B[i];
    }
}

void initData(float *data, int elements)
{
    for (int i = 0; i < elements; i++) {
        data[i] = (float)(rand() & 0xFF) / 10.0f;
    }
}

int main()
{
    setGpu();

    int elements = 512;
    size_t size = elements * sizeof(float);

    // allocate host memory
    float *h_A = (float *)malloc(size);
    float *h_B = (float *)malloc(size);
    float *h_C = (float *)malloc(size);
    if (h_A == NULL || h_B == NULL || h_C == NULL) {
        printf("Failed to allocate host memory\n");
        exit(1);
    }
    memset(h_A, 0, size);
    memset(h_B, 0, size);
    memset(h_C, 0, size);

    // allocate device memory
    float *d_A, *d_B, *d_C;
    cudaMalloc((void **)&d_A, size);
    cudaMalloc((void **)&d_B, size);
    cudaMalloc((void **)&d_C, size);
    if (d_A == NULL || d_B == NULL || d_C == NULL) {
        printf("Failed to allocate device memory\n");
        cudaFree(d_A);
        cudaFree(d_B);
        cudaFree(d_C);
        exit(1);
    }
    cudaMemset(d_A, 0, size);
    cudaMemset(d_B, 0, size);
    cudaMemset(d_C, 0, size);

    srand(768);
    initData(h_A, elements);
    initData(h_B, elements);

    // copy data from host to device
    cudaMemcpy(d_A, h_A, size, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B, size, cudaMemcpyHostToDevice);

    dim3 blockSize(32);
    dim3 gridSize((elements + blockSize.x - 1) / blockSize.x);

    vectorAdd<<<gridSize, blockSize>>>(d_A, d_B, d_C, elements);
    cudaDeviceSynchronize();

    cudaMemcpy(h_C, d_C, size, cudaMemcpyDeviceToHost);
    for (int i = 0; i < 10; i++) {
        printf("A[%d]: %.2f, B[%d]: %.2f, C[%d]: %.2f\n", i, h_A[i], i, h_B[i], i, h_C[i]);
    }

    free(h_A);
    free(h_B);
    free(h_C);
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}