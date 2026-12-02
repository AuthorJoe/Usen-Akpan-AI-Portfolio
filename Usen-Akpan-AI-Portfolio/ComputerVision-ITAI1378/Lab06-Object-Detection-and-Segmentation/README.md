# Lab 06: Object Detection and Image Segmentation

**Notebook:** [Object_Detection_and_Segmentation.ipynb](Object_Detection_and_Segmentation.ipynb)

## Problem Statement

Classification answers "what is in this image?" Real workplace systems usually need more: **where** each object is (detection) and **exactly which pixels** belong to it (segmentation). This lab compares the three tasks using modern pretrained models and explains how their output is evaluated.

## Approach

1. **Object detection with YOLO11 nano:** ran a pretrained detector that returns a bounding box, class label, and confidence score for every object.
2. **Confidence thresholds:** reran detection at three thresholds to see how sensitivity changes the number of detections, and studied Non Maximum Suppression (NMS).
3. **Instance segmentation with YOLO11 seg:** produced a pixel mask for each detected object and compared boxes with masks side by side.
4. **Foundation model segmentation with SAM 2:** prompted Meta's Segment Anything Model 2 with a bounding box to build a detect then segment pipeline.
5. **Evaluation:** visualized Intersection over Union (IoU) and explained precision, recall, and mAP in plain language.

## Results

* On the street scene, YOLO11 found a **bus (94.0% confidence)** and **four people (88.8%, 87.8%, 85.6%, and 62.2%)** in about 90 ms on CPU.
* On the soccer scene, it detected 2 people and 1 tie.
* YOLO11 seg produced 6 object masks on the street scene and 3 on the soccer scene.
* SAM 2 segmented precise object outlines from box prompts but took about 5 seconds per image, compared with under 0.1 seconds for YOLO11.

| Detection | Segmentation |
|---|---|
| ![Detection](results/yolo11_detection_bus.png) | ![Segmentation](results/yolo11_segmentation.png) |

All figures are saved in the [results](results/) folder.

## Key Findings

* A bounding box is enough for counting or locating objects, but tasks such as measuring area, robotic grasping, or medical imaging need a pixel mask.
* Lowering the confidence threshold finds more objects but adds false alarms, so the right threshold depends on whether missing an object or a false alarm costs more.
* SAM 2 does not output category labels, so it pairs best with a detector that says what each object is.
* Specialist models like YOLO11 are fast and labeled; foundation models like SAM 2 are flexible but slower.

## Midterm Project Direction

This lab kicked off my midterm project: an **animal species classifier** that distinguishes cats from dogs using the Microsoft Research and Kaggle Cats vs Dogs data, with plans to extend it into a system that can answer several questions about an image instead of only "cat or dog?".

## Technologies Used

Python, Ultralytics (YOLO11, YOLO11 seg, SAM 2), PyTorch, OpenCV, NumPy, Matplotlib, Google Colab

## Dataset

No dataset is stored here. The lab uses the sample images bundled with the Ultralytics package (bus.jpg and zidane.jpg). Pretrained YOLO11 and SAM 2 weights download automatically on first run; the models were pretrained on the [COCO dataset](https://cocodataset.org/).

## How to Run

Open the notebook in Google Colab and choose **Runtime, Run all**. The first cell installs Ultralytics (pip install ultralytics). A GPU runtime makes SAM 2 much faster.
