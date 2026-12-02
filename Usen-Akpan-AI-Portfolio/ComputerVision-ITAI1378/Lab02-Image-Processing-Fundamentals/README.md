# Lab 02: Image Processing Fundamentals, From Pixels to Perception

**Notebook:** [Image_Processing_Fundamentals.ipynb](Image_Processing_Fundamentals.ipynb)

## Problem Statement

Before an AI model can recognize anything in a photo, the photo has to become numbers. This lab explores how a computer stores an image and how classic image processing operations change those numbers. These same operations (convolution, edge detection, contrast enhancement) are the building blocks that convolutional neural networks later learn on their own.

## Approach

1. **Images as matrices:** loaded an image with OpenCV, converted BGR to RGB, and printed raw pixel values.
2. **Color channels:** split the image into red, green, and blue channels and plotted each channel's histogram.
3. **Grayscale conversion:** compared three methods (OpenCV, simple average, and the weighted 0.299R + 0.587G + 0.114B formula).
4. **Point operations:** adjusted brightness and contrast pixel by pixel.
5. **Neighborhood operations:** applied convolution kernels for blurring, edge detection, and sharpening.
6. **Histogram enhancement:** used histogram equalization and CLAHE on a low contrast image.
7. **Geometric transformations:** rotation, translation, and shear using transformation matrices.
8. **Combined pipelines:** chained operations to build photo filter style effects and connected them to how CNNs work.

## Results

* Converting the 200 x 200 color image to grayscale reduced it from 120,000 values to 40,000 (a two thirds reduction) while keeping the image's structure.
* Channel statistics showed red contributed the most to the sample image (mean 53.9), followed by green (33.3) and blue (26.7).
* Histogram equalization spread clustered pixel values across the full 0 to 255 range, and CLAHE improved contrast locally without over enhancing.

| Image as a matrix | Filtering |
|---|---|
| ![Pixels](results/image_as_matrix.png) | ![Filters](results/filtering_operations.png) |

All figures are saved in the [results](results/) folder.

## Key Findings

* A color image is a 3D matrix (height x width x 3 channels), and a grayscale image is a 2D matrix.
* Point operations change each pixel on its own, while neighborhood operations use the surrounding pixels through a kernel.
* Hand designed kernels for edges and blur are exactly what the first layers of a CNN learn automatically from data.
* The order of operations matters when combining effects.

## Technologies Used

Python, OpenCV, NumPy, Matplotlib, Pillow, Google Colab

## Dataset

No dataset is required. The notebook downloads a small public sample image from Wikimedia Commons and creates a synthetic test image if the download fails.

## How to Run

Open the notebook in Google Colab and choose **Runtime, Run all**. All libraries are preinstalled in Colab; locally, install them with pip install opencv-python numpy matplotlib pillow.
