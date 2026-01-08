"""
Faster R-CNN Object Detection Model

Implements Faster R-CNN with various backbone options for
high-accuracy object detection.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    fasterrcnn_resnet50_fpn_v2,
    fasterrcnn_mobilenet_v3_large_fpn,
    FasterRCNN_ResNet50_FPN_Weights,
    FasterRCNN_ResNet50_FPN_V2_Weights,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from loguru import logger

from ..base import DetectionModel


class FasterRCNN(DetectionModel):
    """
    Faster R-CNN Object Detector
    
    Two-stage object detector with Region Proposal Network (RPN)
    for high-accuracy detection.
    
    Supported backbones:
    - ResNet50-FPN
    - ResNet50-FPN-V2
    - MobileNetV3-Large-FPN
    
    Example:
        >>> detector = FasterRCNN(
        ...     backbone="resnet50_fpn_v2",
        ...     num_classes=91,
        ...     pretrained=True
        ... )
        >>> results = detector.predict(image)
    """
    
    BACKBONE_MAP = {
        "resnet50_fpn": (fasterrcnn_resnet50_fpn, FasterRCNN_ResNet50_FPN_Weights.DEFAULT),
        "resnet50_fpn_v2": (fasterrcnn_resnet50_fpn_v2, FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT),
        "mobilenet_v3_fpn": (fasterrcnn_mobilenet_v3_large_fpn, FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT),
    }
    
    def __init__(
        self,
        backbone: str = "resnet50_fpn_v2",
        num_classes: int = 91,
        pretrained: bool = True,
        pretrained_backbone: bool = True,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        min_size: int = 800,
        max_size: int = 1333,
        device: Optional[str] = None,
    ):
        """
        Initialize Faster R-CNN detector.
        
        Args:
            backbone: Backbone network name
            num_classes: Number of detection classes (including background)
            pretrained: Use pretrained COCO weights
            pretrained_backbone: Use pretrained backbone weights
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            min_size: Minimum input size
            max_size: Maximum input size
            device: Device to run inference on
        """
        if backbone not in self.BACKBONE_MAP:
            raise ValueError(f"Invalid backbone. Choose from: {list(self.BACKBONE_MAP.keys())}")
        
        super().__init__(
            name=f"FasterRCNN-{backbone}",
            num_classes=num_classes,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            device=device,
        )
        
        self.backbone_name = backbone
        self.min_size = min_size
        self.max_size = max_size
        
        # Get backbone constructor and weights
        model_fn, weights = self.BACKBONE_MAP[backbone]
        
        # Initialize model
        if pretrained:
            self.model = model_fn(weights=weights)
        else:
            self.model = model_fn(
                weights=None,
                weights_backbone="IMAGENET1K_V1" if pretrained_backbone else None,
            )
        
        # Modify head for custom number of classes if needed
        if num_classes != 91:  # COCO has 91 classes
            in_features = self.model.roi_heads.box_predictor.cls_score.in_features
            self.model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        
        # Move to device
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # COCO class names for pretrained model
        self.class_names = self._get_coco_classes()
        
        logger.info(f"Faster R-CNN ({backbone}) initialized on {self.device}")
    
    def _get_coco_classes(self) -> List[str]:
        """Get COCO class names."""
        return [
            '__background__', 'person', 'bicycle', 'car', 'motorcycle', 'airplane',
            'bus', 'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
            'N/A', 'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
            'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
            'N/A', 'backpack', 'umbrella', 'N/A', 'N/A', 'handbag', 'tie',
            'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
            'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
            'tennis racket', 'bottle', 'N/A', 'wine glass', 'cup', 'fork',
            'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
            'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
            'couch', 'potted plant', 'bed', 'N/A', 'dining table', 'N/A', 'N/A',
            'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
            'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
            'N/A', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
            'hair drier', 'toothbrush'
        ]
    
    def forward(
        self,
        x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for detection.
        
        Args:
            x: Input tensor of shape (N, 3, H, W), normalized to [0, 1]
            
        Returns:
            Tuple of (boxes, scores, labels) tensors
        """
        # Ensure input is a list of tensors for Faster R-CNN
        if x.dim() == 4:
            images = [x[i] for i in range(x.shape[0])]
        else:
            images = [x]
        
        outputs = self.model(images)
        
        all_boxes = []
        all_scores = []
        all_labels = []
        
        for output in outputs:
            all_boxes.append(output["boxes"])
            all_scores.append(output["scores"])
            all_labels.append(output["labels"])
        
        return (
            torch.cat(all_boxes) if all_boxes else torch.empty(0, 4, device=self.device),
            torch.cat(all_scores) if all_scores else torch.empty(0, device=self.device),
            torch.cat(all_labels) if all_labels else torch.empty(0, device=self.device),
        )
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for Faster R-CNN inference.
        
        Args:
            image: Input image (H, W, C) in BGR format
            
        Returns:
            Preprocessed tensor (1, 3, H, W)
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Convert to tensor and normalize to [0, 1]
        tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).float() / 255.0
        
        return tensor.unsqueeze(0)
    
    def postprocess(
        self,
        output: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> List[Dict[str, Any]]:
        """
        Postprocess Faster R-CNN output.
        
        Args:
            output: Tuple of (boxes, scores, labels)
            
        Returns:
            List of detection dictionaries
        """
        boxes, scores, labels = output
        
        detections = []
        for i in range(len(boxes)):
            if scores[i] >= self.conf_threshold:
                box = boxes[i].cpu().numpy()
                label = int(labels[i].cpu())
                detections.append({
                    "bbox": box.tolist(),
                    "score": float(scores[i].cpu()),
                    "class_id": label,
                    "class_name": self.get_class_name(label),
                })
        
        return detections
    
    def predict(
        self,
        image: Union[np.ndarray, str, Path],
    ) -> List[Dict[str, Any]]:
        """
        Run detection on image.
        
        Args:
            image: Input image (array or path)
            
        Returns:
            List of detection results
        """
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
        
        self.model.eval()
        with torch.no_grad():
            input_tensor = self.preprocess(image)
            input_tensor = input_tensor.to(self.device)
            
            output = self.forward(input_tensor)
            detections = self.postprocess(output)
        
        return detections
    
    def get_class_name(self, class_id: int) -> str:
        """Get class name from class ID."""
        if class_id < len(self.class_names):
            return self.class_names[class_id]
        return f"class_{class_id}"
    
    def set_class_names(self, class_names: List[str]) -> None:
        """Set custom class names."""
        self.class_names = class_names
    
    def train_mode(self) -> None:
        """Set model to training mode."""
        self.model.train()
    
    def eval_mode(self) -> None:
        """Set model to evaluation mode."""
        self.model.eval()
    
    def get_trainable_parameters(self) -> List[nn.Parameter]:
        """Get trainable parameters for fine-tuning."""
        return [p for p in self.model.parameters() if p.requires_grad]

