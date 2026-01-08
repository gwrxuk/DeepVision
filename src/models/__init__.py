"""
DeepVision Models

This module contains implementations of various deep learning models
for computer vision tasks including detection, segmentation, and classification.
"""

from .detection import YOLODetector, FasterRCNN, FPNDetector
from .segmentation import UNet, DeepLabV3
from .classification import EfficientNetClassifier, ResNetClassifier
from .backbones import ResNetBackbone, EfficientNetBackbone

__all__ = [
    # Detection
    "YOLODetector",
    "FasterRCNN", 
    "FPNDetector",
    # Segmentation
    "UNet",
    "DeepLabV3",
    # Classification
    "EfficientNetClassifier",
    "ResNetClassifier",
    # Backbones
    "ResNetBackbone",
    "EfficientNetBackbone",
]

