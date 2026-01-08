"""Detection Models"""

from .yolo import YOLODetector
from .faster_rcnn import FasterRCNN
from .fpn import FPNDetector

__all__ = ["YOLODetector", "FasterRCNN", "FPNDetector"]

