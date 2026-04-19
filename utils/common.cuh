#pragma once
#include <stdlib.h>
#include <stdio.h>

void setGpu()
{
  // check number of GPUs
  int deviceCount = 0;
  cudaGetDeviceCount(&deviceCount);
  if (deviceCount == 0) {
    printf("No CUDA devices found\n");
    exit(1);
  }
  else{
    printf("Found %d CUDA devices\n", deviceCount);
  }

  // set GPU device
  int deviceId = 0;
  cudaError_t error = cudaSetDevice(deviceId);
  if (error != cudaSuccess) {
    printf("Failed to set CUDA device\n");
    exit(1);
  }
  else{
    printf("Set GPU %d for computation\n", deviceId);
  }
}