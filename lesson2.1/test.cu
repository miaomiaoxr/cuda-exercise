#include <stdio.h>

__global__ void helloFromGPU(void) {
    printf("Hello World from GPU!\n");
}

int main(void) {
    // Launch the kernel
    helloFromGPU<<<2, 4>>>();

    // Wait for the GPU to finish before accessing on host
    cudaDeviceSynchronize();

    return 0;
}