# Lab 04: Deep Learning Tutorial, Neural Network for Chihuahua vs Muffin

**Notebook:** [Neural_Network_Chihuahua_vs_Muffin.ipynb](Neural_Network_Chihuahua_vs_Muffin.ipynb)

## Problem Statement

Chihuahuas and blueberry muffins can look surprisingly alike: round tan shapes with dark spots. This lab trains a first neural network in PyTorch to tell the two apart and sets the baseline that the CNN in [Lab 05](../Lab05-CNN-Chihuahua-vs-Muffin/) improves on.

## Approach

1. **Data loading:** used torchvision ImageFolder and DataLoader with resizing (480 x 480), tensor conversion, and normalization transforms.
2. **Model:** a fully connected network that flattens each image and passes it through dense layers of 128, 64, and 32 units with ReLU activations, ending in 2 outputs.
3. **Training:** cross entropy loss with Stochastic Gradient Descent (learning rate 0.1) for 3 epochs, tracking loss and accuracy for both training and validation.
4. **Evaluation:** displayed validation images with their predicted class probabilities.

## Results

| Epoch | Train Accuracy | Validation Accuracy |
|---|---|---|
| 1 | 61.7% | 76.7% |
| 2 | 83.3% | 73.3% |
| 3 | 88.3% | 73.3% |

Training accuracy kept rising while validation accuracy leveled off at about 73%, an early sign that a plain dense network struggles to generalize from images.

![Validation predictions](results/validation_predictions.png)

## Key Findings

* A fully connected network treats an image as one long list of numbers, so it loses the spatial layout of edges and shapes.
* With only 120 training images, a widening gap between training and validation accuracy appears after just a few epochs.
* This result motivated the convolutional approach in Lab 05, which raised validation accuracy to 96.7%.

## Technologies Used

Python, PyTorch, torchvision, NumPy, Matplotlib, Google Colab

## Dataset

This project uses the Chihuahua vs Muffin workshop dataset (120 training images and 30 validation images). It is not stored here; the notebook clones it from [patitimoner/workshop-chihuahua-vs-muffin](https://github.com/patitimoner/workshop-chihuahua-vs-muffin).

## How to Run

Open the notebook in Google Colab and choose **Runtime, Run all**. The first cell clones the dataset automatically. The optional AI prompt cell uses Colab's built in AI features and only works inside Colab.

## Credits

Workshop materials adapted from the chihuahua vs muffin workshop repository linked above.
