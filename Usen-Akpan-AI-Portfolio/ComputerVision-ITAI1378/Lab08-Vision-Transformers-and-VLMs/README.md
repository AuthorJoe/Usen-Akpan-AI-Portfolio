# Lab 08: Vision Transformers and VLMs, Talking to Your Images

**Notebook:** [Vision_Transformers_and_VLMs.ipynb](Vision_Transformers_and_VLMs.ipynb)

## Problem Statement

Vision Language Models (VLMs) can describe images, answer questions about them, and read charts, which makes them attractive for tasks like accessibility. But they can also answer confidently and incorrectly. This lab runs a small open weight VLM for free, uses it for real workforce tasks, and audits whether it is reliable enough to deploy.

## Approach

1. **Vision Transformer patches:** sliced images into 48 pixel and 96 pixel patch grids (64 and 16 patches) to show how a ViT reads an image as a sequence of "words."
2. **Prompt driven job switching:** used **SmolVLM 500M Instruct** as a classifier, an object counter, and an object lister by changing only the prompt, then compared it with the YOLO detector from Lab 06.
3. **Workforce task A, alt text:** compared a weak prompt with a professional prompt for accessibility alt text.
4. **Workforce task B, chart reading:** built a bar chart with known values and checked the model's answers against that ground truth.
5. **Hallucination hunt:** asked trick questions that assume things that are not in the image.
6. **Deployment audit:** tested the model on line, pie, and bar charts for a tutoring center that serves students who are blind or have low vision, then wrote an audit memo.
7. **Bonus challenges:** receipt reading, a tiny detail probe, and a comparison with the smaller SmolVLM 256M model.

## Results

* **Counting:** correctly counted 2 cats and 2 remotes in a COCO photo with no retraining.
* **Chart reading:** answered 4 of 5 questions correctly (80%); it missed the April to May trend, saying "Up" when sales fell from 180 to 165.
* **Hallucination hunt:** on the cat photo it correctly refused both false premises; on the sales chart it failed both, inventing a "person" named "Jan" and a "red sticker" that repeated the chart title.
* **Deployment audit:** all 4 fact checks were correct across the three charts, but descriptions varied between phrasings, it invented a value in one description, and it accepted a false "temperature drop" premise.
* **Recommendation:** deploy with human review, not unsupervised.
* **Bonus:** read a receipt total ($20.50), an item price, and a store name correctly, and read the small "ROOM 214" sign.

| Patch grid | Audit chart |
|---|---|
| ![Patches](results/patch_grid_two_cats.png) | ![Audit](results/audit_line_chart.png) |

All figures are saved in the [results](results/) folder.

## Key Findings

* A VLM's strength is flexibility: one model became a classifier, counter, or describer just by changing the question.
* Specialist detectors like YOLO still win on precision, speed, and structured output.
* Testing on data with known answers is essential; without ground truth, fluent but wrong answers get counted as correct.
* False premise questions are a serious risk, because the model may invent details instead of correcting the user.

## Technologies Used

Python, Hugging Face Transformers, SmolVLM 500M and 256M Instruct, PyTorch, Pillow, Matplotlib, NumPy, Google Colab

## Dataset

No dataset is stored here. The lab downloads one public sample photo and one COCO validation image ([COCO dataset](https://cocodataset.org/)), and all charts and the receipt are generated in the notebook so their true values are known. Model weights download from Hugging Face on first run.

## How to Run

Open the notebook in Google Colab, select a **GPU runtime**, and choose **Runtime, Run all**. Locally, install the libraries with pip install transformers torch pillow matplotlib.
