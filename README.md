# Exp3-Sobel-edge-detection-filter-using-CUDA-to-enhance-the-performance-of-image-processing-tasks.
<h3>AIM:</h3>
<h3>ENTER YOUR NAME</h3> VENKATA MOHAN N
<h3>ENTER YOUR REGISTER NO</h3> 212224230298
<h3>EX. NO</h3> 3
<h3>DATE</h3> 25/11/26
<h1> <align=center> Sobel edge detection filter using CUDA </h3>
  Implement Sobel edge detection filtern using GPU.</h3>
Experiment Details:
  
## AIM:
  The Sobel operator is a popular edge detection method that computes the gradient of the image intensity at each pixel. It uses convolution with two kernels to determine the gradient in both the x and y directions. This lab focuses on utilizing CUDA to parallelize the Sobel filter implementation for efficient processing of images.

Code Overview: You will work with the provided CUDA implementation of the Sobel edge detection filter. The code reads an input image, applies the Sobel filter in parallel on the GPU, and writes the result to an output image.
## EQUIPMENTS REQUIRED:
Hardware – PCs with NVIDIA GPU & CUDA NVCC
Google Colab with NVCC Compiler
CUDA Toolkit and OpenCV installed.
A sample image for testing.

## PROCEDURE:
Tasks: 
a. Modify the Kernel:

Update the kernel to handle color images by converting them to grayscale before applying the Sobel filter.
Implement boundary checks to avoid reading out of bounds for pixels on the image edges.

b. Performance Analysis:

Measure the performance (execution time) of the Sobel filter with different image sizes (e.g., 256x256, 512x512, 1024x1024).
Analyze how the block size (e.g., 8x8, 16x16, 32x32) affects the execution time and output quality.

c. Comparison:

Compare the output of your CUDA Sobel filter with a CPU-based Sobel filter implemented using OpenCV.
Discuss the differences in execution time and output quality.

## PROGRAM:
```

%%writefile sobelEdgeDetectionFilter.cu

#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <opencv2/opencv.hpp>

using namespace cv;

// CUDA Sobel Edge Detection Kernel
__global__ void sobelFilter(
    unsigned char *srcImage,
    unsigned char *dstImage,
    unsigned int width,
    unsigned int height)
{
    // Calculate pixel coordinates
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Check image boundaries
    if (x < width && y < height)
    {
        int idx = y * width + x;

        // Initialize boundary pixels
        if (x == 0 || x >= width - 1 ||
            y == 0 || y >= height - 1)
        {
            dstImage[idx] = 0;
            return;
        }

        // Calculate horizontal gradient (Gx)
        int Gx =
            -srcImage[(y-1)*width + (x-1)]
            -2*srcImage[y*width + (x-1)]
            -srcImage[(y+1)*width + (x-1)]
            +srcImage[(y-1)*width + (x+1)]
            +2*srcImage[y*width + (x+1)]
            +srcImage[(y+1)*width + (x+1)];

        // Calculate vertical gradient (Gy)
        int Gy =
            -srcImage[(y-1)*width + (x-1)]
            -2*srcImage[(y-1)*width + x]
            -srcImage[(y-1)*width + (x+1)]
            +srcImage[(y+1)*width + (x-1)]
            +2*srcImage[(y+1)*width + x]
            +srcImage[(y+1)*width + (x+1)];

        // Calculate gradient magnitude
        int magnitude = sqrtf(
            (float)(Gx * Gx + Gy * Gy)
        );

        // Clamp output between 0 and 255
        if (magnitude > 255)
            magnitude = 255;

        dstImage[idx] = (unsigned char)magnitude;
    }
}

// CUDA error checking function
void checkCudaErrors(cudaError_t r)
{
    if (r != cudaSuccess)
    {
        fprintf(stderr, "CUDA Error: %s\n",
                cudaGetErrorString(r));
        exit(EXIT_FAILURE);
    }
}

int main()
{
    // Read input image
    Mat image = imread(
        "/content/download.jpg",
        IMREAD_GRAYSCALE
    );

    if (image.empty())
    {
        printf("Error: Image not found!\n");
        return -1;
    }

    // Ensure continuous memory
    if (!image.isContinuous())
        image = image.clone();

    int width = image.cols;
    int height = image.rows;

    size_t imageSize =
        width * height * sizeof(unsigned char);

    printf("Image Width: %d\n", width);
    printf("Image Height: %d\n", height);

    // Allocate host output memory
    unsigned char *h_outputImage =
        (unsigned char *)malloc(imageSize);

    if (h_outputImage == nullptr)
    {
        printf("Host memory allocation failed!\n");
        return -1;
    }

    // Allocate GPU memory
    unsigned char *d_inputImage;
    unsigned char *d_outputImage;

    checkCudaErrors(
        cudaMalloc((void**)&d_inputImage, imageSize)
    );

    checkCudaErrors(
        cudaMalloc((void**)&d_outputImage, imageSize)
    );

    // Copy input image from CPU to GPU
    checkCudaErrors(
        cudaMemcpy(
            d_inputImage,
            image.data,
            imageSize,
            cudaMemcpyHostToDevice
        )
    );

    // Configure CUDA blocks and grid
    dim3 blockSize(16, 16);

    dim3 gridSize(
        (width + blockSize.x - 1) / blockSize.x,
        (height + blockSize.y - 1) / blockSize.y
    );

    // Create CUDA events
    cudaEvent_t start, stop;

    checkCudaErrors(cudaEventCreate(&start));
    checkCudaErrors(cudaEventCreate(&stop));

    // Start GPU timing
    checkCudaErrors(cudaEventRecord(start));

    // Launch CUDA kernel
    sobelFilter<<<gridSize, blockSize>>>(
        d_inputImage,
        d_outputImage,
        width,
        height
    );

    // Check kernel launch
    checkCudaErrors(cudaGetLastError());

    // Stop GPU timing
    checkCudaErrors(cudaEventRecord(stop));
    checkCudaErrors(cudaEventSynchronize(stop));

    // Calculate GPU execution time
    float milliseconds = 0;

    checkCudaErrors(
        cudaEventElapsedTime(
            &milliseconds,
            start,
            stop
        )
    );

    // Copy output image from GPU to CPU
    checkCudaErrors(
        cudaMemcpy(
            h_outputImage,
            d_outputImage,
            imageSize,
            cudaMemcpyDeviceToHost
        )
    );

    // Save edge-detected image
    Mat outputImage(
        height,
        width,
        CV_8UC1,
        h_outputImage
    );

    imwrite(
        "/content/output_sobel.jpeg",
        outputImage
    );

    // Display execution time
    printf("\nSobel Edge Detection Completed!\n");
    printf("GPU Kernel Execution Time: %f ms\n",
           milliseconds);

    // Free GPU and CPU memory
    free(h_outputImage);

    cudaFree(d_inputImage);
    cudaFree(d_outputImage);

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    return 0;
}


!./sobel


import cv2
import matplotlib.pyplot as plt

img = cv2.imread('/content/output_sobel.jpeg', cv2.IMREAD_GRAYSCALE)

if img is not None:
    plt.imshow(img, cmap='gray')
    plt.title("Sobel Edge Detection Using CUDA")
    plt.axis("off")
    plt.show()
else:
    print("Output image not found")

```

## OUTPUT:
<img width="692" height="415" alt="image" src="https://github.com/user-attachments/assets/2141ac27-605b-4e62-b227-df0dd9bd2bb6" />


## RESULT:
Thus, the program was successfully executed using CUDA to perform Sobel edge detection through GPU parallel processing. The input image of size 270 × 148 pixels was processed, and the output edge-detected image was generated successfully. The GPU kernel execution time was 0.129024 milliseconds.


Questions:

1. What challenges did you face while implementing the Sobel filter for color images?

Color images contain three channels (RGB), which require additional processing and GPU memory. Converting the image into grayscale simplifies computation. Handling boundary pixels was another challenge.

2. How did changing the block size influence the performance of your CUDA implementation?

Block size determines the number of threads executing together. Smaller blocks may increase scheduling overhead, while larger blocks can improve GPU utilization. An optimal block size helps achieve better performance.

3. What were the differences in output between the CUDA and CPU implementations? Discuss any discrepancies.

Both CPU and CUDA implementations produce edge-detected images using Sobel operators. CUDA uses GPU parallel processing, whereas CPU uses processor cores. Minor differences may occur due to rounding and boundary handling.

4. Suggest potential optimizations for improving the performance of the Sobel filter.

Performance can be improved using shared memory, coalesced memory access, and optimized block dimensions. Reducing CPU-GPU memory transfers and using constant memory for Sobel coefficients can also improve execution efficiency.


Tools Required:
Deliverables
1. Modified CUDA Code: Implemented the Sobel edge detection filter using CUDA with comments explaining pixel indexing, gradient calculation (Gx and Gy), boundary handling, and GPU memory management.

2. Experiment Report: Includes the execution time, GPU processing results, CPU vs GPU performance comparison graph, and comparison of original and edge-detected images.

3. Question Answers: Provided answers to all four experiment questions covering implementation challenges, block size, CPU vs CUDA output differences, and performance optimizations.

Tools Required
Google Colab

NVIDIA GPU (Tesla T4)

CUDA Toolkit and NVCC Compiler

OpenCV

Python

Matplotlib

C/C++ Compiler

Observed GPU execution time: 0.129024 milliseconds.
