# ITAI 1378: Computer Vision and AI

**Student:** Usen Akpan
**Instructor:** Professor Patricia McManus
**Semester:** Fall 2026, Houston City College

## Course Overview

This course moves from the foundations of digital images to modern AI vision systems. Each lab builds on the last: first I learned how a computer stores and manipulates an image, then how to turn images into features for classical machine learning, then how neural networks and CNNs learn those features on their own, and finally how detection models, segmentation models, and vision language models are used in real workplaces.

## Learning Path

| Lab | Topic | Main Tools | Key Result |
|---|---|---|---|
| [01](Lab01-Facial-Recognition-Research/) | Facial recognition research report | Research and writing | Explained verification vs identification and the ethics of deployment |
| [02](Lab02-Image-Processing-Fundamentals/) | Image processing fundamentals | OpenCV, NumPy, Matplotlib | Built a full pipeline of point, filter, histogram, and geometric operations |
| [03](Lab03-Classical-ML-Face-Recognition/) | Classical ML for face recognition | scikit learn, scikit image | SVM with HOG: 96.3% validation accuracy, 3.7 point overfitting gap |
| [04](Lab04-Neural-Network-Chihuahua-vs-Muffin/) | Fully connected neural network | PyTorch | 76.7% peak validation accuracy in 3 epochs |
| [05](Lab05-CNN-Chihuahua-vs-Muffin/) | Convolutional neural network | PyTorch, torchvision | 96.7% validation accuracy, six experiments on epochs, learning rate, and depth |
| [06](Lab06-Object-Detection-and-Segmentation/) | Object detection and segmentation | Ultralytics YOLO11, SAM 2 | Detected a bus at 94% confidence, compared boxes, masks, and prompted segmentation |
| [08](Lab08-Vision-Transformers-and-VLMs/) | Vision transformers and VLMs | Hugging Face Transformers, SmolVLM | Audited a VLM on charts with known answers and recommended deployment with human review |

## Skills Developed

* Reading images as matrices and working with color spaces
* Engineering features (HOG, LBP) and comparing classical classifiers
* Detecting overfitting with proper train, validation, and test splits and cross validation
* Training and tuning neural networks and CNNs in PyTorch
* Running pretrained detection and segmentation models and reading their metrics (IoU, precision, recall)
* Prompting vision language models and testing their answers against ground truth

## How to Run the Notebooks

Every lab was built in Google Colab. Open any notebook on GitHub, then use **File, Open notebook, GitHub** in Colab (or upload the file) and choose **Runtime, Run all**. Labs 05 and 08 run faster with a GPU runtime. Each project README lists its libraries and datasets.
