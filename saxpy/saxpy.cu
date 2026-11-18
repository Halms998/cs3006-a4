#include <stdio.h>
#include <stdlib.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <driver_functions.h>

#include "CycleTimer.h"

// Wrap every CUDA call: print where it failed and stop, so a failed
// cudaMalloc cannot silently turn into wrong results later.
#define cudaCheck(call)                                                   \
    do {                                                                  \
        cudaError_t e_ = (call);                                          \
        if (e_ != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error at %s:%d: %s -> %s\n",            \
                    __FILE__, __LINE__, #call, cudaGetErrorString(e_));   \
            exit(1);                                                      \
        }                                                                 \
    } while (0)

// return GB/sec (bytes / 1024^3, so this is really GiB/s)
float GBPerSec(int bytes, float sec) {
  return static_cast<float>(bytes) / (1024. * 1024. * 1024.) / sec;
}

__global__ void
saxpy_kernel(int N, float alpha, float* x, float* y, float* result) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N)
       result[index] = alpha * x[index] + y[index];
}

void saxpyCuda(int N, float alpha, float* xarray, float* yarray, float* resultarray) {

    int totalBytes = sizeof(float) * 3 * N;

    const int threadsPerBlock = 512;
    const int blocks = (N + threadsPerBlock - 1) / threadsPerBlock;

    float* device_x = nullptr;
    float* device_y = nullptr;
    float* device_result = nullptr;

    size_t arrayBytes = (size_t)N * sizeof(float);

    // allocate device memory (not timed)
    cudaCheck(cudaMalloc(&device_x, arrayBytes));
    cudaCheck(cudaMalloc(&device_y, arrayBytes));
    cudaCheck(cudaMalloc(&device_result, arrayBytes));

    // timer 1 starts: includes copies in, kernel, copy out
    double startTime = CycleTimer::currentSeconds();

    cudaCheck(cudaMemcpy(device_x, xarray, arrayBytes, cudaMemcpyHostToDevice));
    cudaCheck(cudaMemcpy(device_y, yarray, arrayBytes, cudaMemcpyHostToDevice));

    // timer 2 starts: kernel only
    double kernelStart = CycleTimer::currentSeconds();
    saxpy_kernel<<<blocks, threadsPerBlock>>>(N, alpha, device_x, device_y, device_result);
    cudaCheck(cudaDeviceSynchronize());   // launches are asynchronous: wait for the kernel
    double kernelEnd = CycleTimer::currentSeconds();

    cudaCheck(cudaMemcpy(resultarray, device_result, arrayBytes, cudaMemcpyDeviceToHost));

    // timer 1 ends
    double endTime = CycleTimer::currentSeconds();

    cudaError_t errCode = cudaPeekAtLastError();
    if (errCode != cudaSuccess) {
        fprintf(stderr, "WARNING: A CUDA error occured: code=%d, %s\n",
                errCode, cudaGetErrorString(errCode));
    }

    double overallDuration = endTime - startTime;
    double kernelDuration = kernelEnd - kernelStart;
    printf("Effective BW by CUDA saxpy (with copies): %.3f ms\t\t[%.3f GB/s]\n",
           1000.f * overallDuration, GBPerSec(totalBytes, overallDuration));
    printf("Effective BW by CUDA saxpy (kernel only): %.3f ms\t\t[%.3f GB/s]\n",
           1000.f * kernelDuration, GBPerSec(totalBytes, kernelDuration));

    cudaCheck(cudaFree(device_x));
    cudaCheck(cudaFree(device_y));
    cudaCheck(cudaFree(device_result));
}

void printCudaInfo() {
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    printf("---------------------------------------------------------\n");
    printf("Found %d CUDA devices\n", deviceCount);

    for (int i=0; i<deviceCount; i++) {
        cudaDeviceProp deviceProps;
        cudaGetDeviceProperties(&deviceProps, i);
        printf("Device %d: %s\n", i, deviceProps.name);
        printf("   SMs:        %d\n", deviceProps.multiProcessorCount);
        printf("   Global mem: %.0f MB\n",
               static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
        printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
    }
    printf("---------------------------------------------------------\n");
}
