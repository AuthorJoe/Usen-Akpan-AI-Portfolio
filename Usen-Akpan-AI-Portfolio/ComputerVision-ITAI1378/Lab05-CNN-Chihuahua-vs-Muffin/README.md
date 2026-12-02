# Lab 05: Chihuahua vs Muffin Classifier with a Convolutional Neural Network

**Notebook:** [CNN_Chihuahua_vs_Muffin.ipynb](CNN_Chihuahua_vs_Muffin.ipynb)
**Reflective journal:** [Lab05_Reflective_Journal.pdf](Lab05_Reflective_Journal.pdf)

## Problem Statement

Classify images as either a chihuahua or a blueberry muffin, a famously tricky pair because of their similar colors, shapes, and dark spots. The goal was to beat the fully connected network from [Lab 04](../Lab04-Neural-Network-Chihuahua-vs-Muffin/) by using convolutions that understand image structure, and then to test how training choices change performance.

## Approach

1. **Data preparation:** resized images to 224 x 224, applied random horizontal flips and rotations to the training set, and normalized with ImageNet statistics.
2. **Model:** a CNN with three convolutional blocks (32, 64, and 128 filters, each 3 x 3 with ReLU and 2 x 2 max pooling), followed by a 512 unit dense layer with 0.5 dropout and 2 outputs.
3. **Training:** cross entropy loss with the Adam optimizer (learning rate 0.001) for 10 epochs, with fixed random seeds for reproducibility.
4. **Error analysis:** listed and displayed the misclassified validation images.
5. **Experiments:** retrained a fresh model for each configuration with the same data and seed, changing one setting at a time.

## Results

**Main run:** 96.7% validation accuracy (29 of 30 images); the single error was a chihuahua predicted as a muffin.

| Experiment | Final Validation Accuracy | Best Validation Accuracy | Final Train Accuracy | Time |
|---|---|---|---|---|
| A. Baseline (Adam, lr 0.001, 10 epochs) | 0.933 | 0.967 | 0.958 | 98 s |
| B. More epochs (20) | 0.933 | 1.000 | 1.000 | 196 s |
| C. Lower learning rate (0.0001) | 0.900 | 0.967 | 0.958 | 99 s |
| D. Higher learning rate (0.01) | 0.567 | 0.567 | 0.542 | 97 s |
| E. Deeper CNN (4 conv blocks) | 1.000 | 1.000 | 0.892 | 92 s |
| F. Traditional NN (SGD, lr 0.1, 10 epochs) | 0.767 | 0.933 | 0.925 | 8 s |

![Experiment comparison](results/experiment_comparison.png)

| Sample predictions | Misclassified image |
|---|---|
| ![Predictions](results/sample_predictions.png) | ![Errors](results/misclassified_images.png) |

## Key Findings

* Convolutions share small learned filters across the whole image, so the CNN learns edges, textures, and parts instead of memorizing pixel positions. It was steadier than the traditional network, which swung between 93.3% and 76.7%.
* A learning rate of 0.01 was too large and the model never learned (56.7%, close to chance).
* Training for 20 epochs pushed training accuracy to 100% without a reliable validation gain, an early sign of overfitting.
* With only 30 validation images, one image equals 3.3 percentage points, so small differences between runs are mostly noise.

## Technologies Used

Python, PyTorch, torchvision, torchsummary, NumPy, pandas, Matplotlib, tqdm, Google Colab

## Dataset

This project uses the Chihuahua vs Muffin workshop dataset (120 training images and 30 validation images). It is not stored here; the notebook clones it from [patitimoner/workshop-chihuahua-vs-muffin](https://github.com/patitimoner/workshop-chihuahua-vs-muffin).

## How to Run

Open the notebook in Google Colab, select a GPU runtime for faster training (it also runs on CPU), and choose **Runtime, Run all**. The setup cell installs torchsummary if it is missing and clones the dataset.

## Credits

The original idea and starter code come from [DeepSense.ai](https://deepsense.ai/keras-vs-pytorch-avp-transfer-learning/) and the workshop repository linked above.
