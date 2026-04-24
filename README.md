# People Mask Detection

## Project Overview
This project is a simple computer vision demo for detecting people and face masks in webcam video using OpenCV.

## Files

- `mask_counter.py.py`
  - Main Python script.
  - Uses OpenCV's HOG pedestrian detector to count people in a frame.
  - Uses a face detection model (`deploy.prototxt` + `res10_300x300_ssd_iter_140000.caffemodel`) to locate faces.
  - Uses an additional mask detection model (`mask_detector.prototxt` + `mask_detector.caffemodel`) to classify detected faces as wearing a mask or not.

- `deploy.prototxt`
  - Caffe model architecture file for face detection.
  - Defines the network layers and how input images are processed.

- `res10_300x300_ssd_iter_140000.caffemodel`
  - Pre-trained Caffe weights for the face detection model.
  - Works together with `deploy.prototxt`.

- `mask_detector.prototxt`
  - Caffe model architecture file for mask detection.
  - Defines the network layers for classifying faces as masked or not.

- `README.md`
  - This file, providing project documentation.

## Requirements

- Python 3.x
- OpenCV for Python
- NumPy

## Installation

```bash
pip install opencv-python-headless numpy
```

> Note: Depending on your environment, you may want `opencv-python` instead of `opencv-python-headless`.

## Usage

```bash
python mask_counter.py.py
```

Then press `q` to quit the webcam window.

## Important

The script also expects this additional file, which is not currently included in this directory:

- `mask_detector.caffemodel`

If you do not have this file, the script will fail when trying to load the mask detection model.

To obtain `mask_detector.caffemodel`, download it from a reliable source such as:
- https://github.com/chandrikadeb7/Face-Mask-Detection/releases/download/v1.0/mask_detector.caffemodel

Or train your own model using a dataset of masked and unmasked faces.

## What it does

1. Opens the webcam.
2. Detects people using HOG + SVM.
3. For each detected person, detects faces using the SSD face detector.
4. Classifies each detected face as `Mask` or `No Mask`.
5. Draws bounding boxes and labels on the video feed.
6. Displays counts of people, masks, and no-mask detections.
