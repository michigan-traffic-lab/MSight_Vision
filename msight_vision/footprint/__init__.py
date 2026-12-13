"""The fisheye footprint detector (production model ``anchor_c``): inference code.

A fisheye frame is cut into upright pinhole views (a ring of 6 views + one straight down, 640 x 640); a YOLO26x
image network with a stride-4 level finds road users as heatmap peaks, and a deformable-attention decoder predicts
each one's ground contact point, footprint corners, contact covariance and validity.

  camera.py    fisheye camera model, the upright views and their layout
  geometry.py  view pixel <-> ground geometry
  model.py     the network (image network wrapper, heatmap, anchor head, decoder)
  detector.py  deployment inference (fixed shapes, CUDA graph, optional TensorRT dense part)
  trt.py       TensorRT engine build / cache per GPU

These five files are unmodified copies of the detector's release (``release/detection/footprint``); training,
dataset and evaluation code live there. Keep them in sync with the release instead of editing them here: the view
layout and the network definition must match the checkpoint. The MSight wrapper is
``msight_vision.detector_footprint.YoloViewFootprintDetector``.
"""
