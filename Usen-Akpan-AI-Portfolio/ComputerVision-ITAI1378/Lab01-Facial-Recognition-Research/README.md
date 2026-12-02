# Lab 01: Facial Recognition in Computer Vision (Research Report)

**Report:** [Facial_Recognition_in_Computer_Vision.pdf](Facial_Recognition_in_Computer_Vision.pdf)

## Problem Statement

Facial recognition is one of the most visible uses of computer vision. This report explains how the technology works, where it is used, and what risks come with it, to build a foundation for the hands on labs that follow.

## Approach

Researched facial recognition using sources including the National Institute of Standards and Technology (NIST) face recognition evaluations, then organized the findings into a written report covering the application, the technology behind it, its benefits and challenges, and its future.

## Key Findings

* **Detection is not recognition.** Face detection finds whether a face is present, while recognition determines whose face it is.
* **Two modes:** one to one verification (is this person who they claim to be?) and one to many identification (does this face match anyone in a database?).
* **How it works:** a camera captures the image, the system locates the face, measures features such as the eyes, nose, mouth, and jaw, and compares the resulting representation with stored ones using deep learning.
* **Image quality matters:** lighting, camera angle, resolution, expressions, and masks all affect accuracy.
* **Benefits:** convenient device unlocking, faster identity verification, and support for security and public safety.
* **Challenges:** false matches can have serious consequences, NIST has documented accuracy differences across demographic groups, and the technology raises privacy concerns.
* **Conclusion:** success should be measured not only by accuracy but by how responsibly the technology is used.

## Connection to Later Labs

This report connects directly to [Lab 03](../Lab03-Classical-ML-Face-Recognition/), where I built a face recognition model with classical machine learning and saw firsthand how limited data and overfitting affect accuracy.

## Technologies Discussed

Computer vision, deep learning, cameras and image sensors, GPUs, biometric databases
