#include <stdio.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <driver_functions.h>

#include <thrust/scan.h>
#include <thrust/device_ptr.h>
#include <thrust/device_malloc.h>
#include <thrust/device_free.h>

#include "CycleTimer.h"

#define THREADS_PER_BLOCK 256

// Stop with a clear message if a CUDA call fails.
#define cudaCheck(call)                                                   \
    do {                                                                  \
        cudaError_t e_ = (call);                                          \
        if (e_ != cudaSuccess) {                                          \
            fprintf(stderr, "CUDA error at %s:%d: %s -> %s\n",            \
                    __FILE__, __LINE__, #call, cudaGetErrorString(e_));   \
            exit(1);                                                      \
        }                                                                 \
    } while (0)

// helper function to round an integer up to the next power of 2
static inline int nextPow2(int n) {
    n--;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
    n++;
    return n;
}

// ---------------------------------------------------------------------
// Kernels for the work-efficient scan (up-sweep, then down-sweep).
// numThreads is how many tree nodes exist at this level, so each launch
// has exactly one thread per iteration of the parallel inner loop.
// ---------------------------------------------------------------------
__global__ void upsweep_kernel(int numThreads, int two_d, int* data) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numThreads) return;
    int two_dplus1 = 2 * two_d;
    int i = t * two_dplus1;
    data[i + two_dplus1 - 1] += data[i + two_d - 1];
}

__global__ void downsweep_kernel(int numThreads, int two_d, int* data) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= numThreads) return;
    int two_dplus1 = 2 * two_d;
    int i = t * two_dplus1;
    int tmp = data[i + two_d - 1];
    data[i + two_d - 1] = data[i + two_dplus1 - 1];
    data[i + two_dplus1 - 1] += tmp;
}

// exclusive_scan: in-place on `result` (cudaScan copies the input there
// already). `input` is not used. The array length is rounded up to a
// power of two, as the harness allocated it.
void exclusive_scan(int* input, int N, int* result)
{
    int rounded = nextPow2(N);

    // Up-sweep: levels with two_d = 1, 2, 4, ..., rounded/2.
    // The last level has rounded / (2*two_d) = 1 thread.
    for (int two_d = 1; two_d <= rounded / 2; two_d *= 2) {
        int numThreads = rounded / (2 * two_d);
        int blocks = (numThreads + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        upsweep_kernel<<<blocks, THREADS_PER_BLOCK>>>(numThreads, two_d, result);
    }

    // The total sits in the last element; the exclusive scan starts it at 0.
    cudaCheck(cudaMemset(result + rounded - 1, 0, sizeof(int)));

    // Down-sweep: levels in reverse order, rounded/2 down to 1.
    for (int two_d = rounded / 2; two_d >= 1; two_d /= 2) {
        int numThreads = rounded / (2 * two_d);
        int blocks = (numThreads + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        downsweep_kernel<<<blocks, THREADS_PER_BLOCK>>>(numThreads, two_d, result);
    }
}


//
// cudaScan --
//
// This function is a timing wrapper around the student's
// implementation of scan - it copies the input to the GPU
// and times the invocation of the exclusive_scan() function
// above. Students should not modify it.
double cudaScan(int* inarray, int* end, int* resultarray)
{
    int* device_result;
    int* device_input;
    int N = end - inarray;  

    // This code rounds the arrays provided to exclusive_scan up
    // to a power of 2, but elements after the end of the original
    // input are left uninitialized and not checked for correctness.
    //
    // Student implementations of exclusive_scan may assume an array's
    // allocated length is a power of 2 for simplicity. This will
    // result in extra work on non-power-of-2 inputs, but it's worth
    // the simplicity of a power of two only solution.

    int rounded_length = nextPow2(end - inarray);
    
    cudaMalloc((void **)&device_result, sizeof(int) * rounded_length);
    cudaMalloc((void **)&device_input, sizeof(int) * rounded_length);

    // For convenience, both the input and output vectors on the
    // device are initialized to the input values. This means that
    // students are free to implement an in-place scan on the result
    // vector if desired.  If you do this, you will need to keep this
    // in mind when calling exclusive_scan from find_repeats.
    cudaMemcpy(device_input, inarray, (end - inarray) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(device_result, inarray, (end - inarray) * sizeof(int), cudaMemcpyHostToDevice);

    double startTime = CycleTimer::currentSeconds();

    exclusive_scan(device_input, N, device_result);

    // Wait for completion
    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();
       
    cudaMemcpy(resultarray, device_result, (end - inarray) * sizeof(int), cudaMemcpyDeviceToHost);

    double overallDuration = endTime - startTime;
    return overallDuration; 
}


// cudaScanThrust --
//
// Wrapper around the Thrust library's exclusive scan function
// As above in cudaScan(), this function copies the input to the GPU
// and times only the execution of the scan itself.
double cudaScanThrust(int* inarray, int* end, int* resultarray) {

    int length = end - inarray;
    thrust::device_ptr<int> d_input = thrust::device_malloc<int>(length);
    thrust::device_ptr<int> d_output = thrust::device_malloc<int>(length);
    
    cudaMemcpy(d_input.get(), inarray, length * sizeof(int), cudaMemcpyHostToDevice);

    double startTime = CycleTimer::currentSeconds();

    thrust::exclusive_scan(d_input, d_input + length, d_output);

    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();
   
    cudaMemcpy(resultarray, d_output.get(), length * sizeof(int), cudaMemcpyDeviceToHost);

    thrust::device_free(d_input);
    thrust::device_free(d_output);

    double overallDuration = endTime - startTime;
    return overallDuration; 
}


// ---------------------------------------------------------------------
// find_repeats kernels
// ---------------------------------------------------------------------

// flags[i] = 1 if input[i] == input[i+1]. Positions >= length-1 get 0, so
// the last real element never reads input[length] and the padding past
// `length` (up to the power-of-two size) never counts.
__global__ void flag_repeats_kernel(int length, int rounded, const int* input, int* flags) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rounded) return;
    flags[i] = (i < length - 1 && input[i] == input[i + 1]) ? 1 : 0;
}

// prefix[i] = number of repeats before i, which is exactly the slot where
// index i goes in the output if it is itself a repeat.
__global__ void scatter_repeats_kernel(int length, const int* input,
                                       const int* prefix, int* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < length - 1 && input[i] == input[i + 1])
        output[prefix[i]] = i;
}

// find_repeats --
//
// Returns the number of indices i with device_input[i] == device_input[i+1],
// and writes those indices (in increasing order) to device_output.
int find_repeats(int* device_input, int length, int* device_output) {

    int rounded = nextPow2(length);
    int blocks = (rounded + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    int* device_flags = nullptr;
    cudaCheck(cudaMalloc((void**)&device_flags, sizeof(int) * rounded));

    // 1) flag each repeat
    flag_repeats_kernel<<<blocks, THREADS_PER_BLOCK>>>(length, rounded, device_input, device_flags);

    // 2) exclusive scan of the flags, in place
    exclusive_scan(device_flags, length, device_flags);

    // 3) the last flag is always 0, so the total count = prefix[length-1]
    int count = 0;
    cudaCheck(cudaMemcpy(&count, device_flags + (length - 1), sizeof(int),
                         cudaMemcpyDeviceToHost));

    // 4) each repeat writes its own index to its slot
    int blocks2 = (length + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    scatter_repeats_kernel<<<blocks2, THREADS_PER_BLOCK>>>(length, device_input,
                                                           device_flags, device_output);
    cudaCheck(cudaGetLastError());

    cudaCheck(cudaFree(device_flags));
    return count;
}


//
// cudaFindRepeats --
//
// Timing wrapper around find_repeats. You should not modify this function.
double cudaFindRepeats(int *input, int length, int *output, int *output_length) {

    int *device_input;
    int *device_output;
    int rounded_length = nextPow2(length);
    
    cudaMalloc((void **)&device_input, rounded_length * sizeof(int));
    cudaMalloc((void **)&device_output, rounded_length * sizeof(int));
    cudaMemcpy(device_input, input, length * sizeof(int), cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();
    double startTime = CycleTimer::currentSeconds();
    
    int result = find_repeats(device_input, length, device_output);

    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();

    // set output count and results array
    *output_length = result;
    cudaMemcpy(output, device_output, length * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(device_input);
    cudaFree(device_output);

    float duration = endTime - startTime; 
    return duration;
}



void printCudaInfo()
{
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    printf("---------------------------------------------------------\n");
    printf("Found %d CUDA devices\n", deviceCount);

    for (int i=0; i<deviceCount; i++)
    {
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
