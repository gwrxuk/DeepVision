"""
Feature Pyramid Network (FPN) Detection Model

Implements FPN-based object detection for multi-scale feature extraction
and improved small object detection.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.ops import boxes as box_ops
from loguru import logger

from ..base import DetectionModel


class FPNNeck(nn.Module):
    """
    Feature Pyramid Network Neck
    
    Creates multi-scale feature maps for improved detection at various scales.
    """
    
    def __init__(
        self,
        in_channels_list: List[int],
        out_channels: int = 256,
    ):
        super().__init__()
        
        self.lateral_convs = nn.ModuleList()
        self.output_convs = nn.ModuleList()
        
        for in_channels in in_channels_list:
            lateral_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
            output_conv = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            
            self.lateral_convs.append(lateral_conv)
            self.output_convs.append(output_conv)
        
        # Extra layers for higher pyramid levels
        self.extra_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
            for _ in range(2)
        ])
    
    def forward(self, features: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Build feature pyramid from backbone features.
        
        Args:
            features: List of feature maps from backbone [C2, C3, C4, C5]
            
        Returns:
            List of pyramid features [P2, P3, P4, P5, P6, P7]
        """
        # Lateral connections
        laterals = [
            lateral_conv(features[i])
            for i, lateral_conv in enumerate(self.lateral_convs)
        ]
        
        # Top-down pathway with lateral connections
        for i in range(len(laterals) - 2, -1, -1):
            laterals[i] = laterals[i] + F.interpolate(
                laterals[i + 1],
                size=laterals[i].shape[-2:],
                mode="nearest"
            )
        
        # Output convolutions
        outputs = [
            output_conv(laterals[i])
            for i, output_conv in enumerate(self.output_convs)
        ]
        
        # Extra pyramid levels
        last_feature = outputs[-1]
        for extra_conv in self.extra_convs:
            last_feature = F.relu(extra_conv(last_feature))
            outputs.append(last_feature)
        
        return outputs


class FPNHead(nn.Module):
    """
    Detection head for FPN features.
    """
    
    def __init__(
        self,
        in_channels: int = 256,
        num_classes: int = 80,
        num_anchors: int = 9,
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        
        # Shared convolution layers
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        
        # Classification head
        self.cls_head = nn.Conv2d(
            in_channels,
            num_anchors * num_classes,
            kernel_size=3,
            padding=1
        )
        
        # Regression head
        self.reg_head = nn.Conv2d(
            in_channels,
            num_anchors * 4,
            kernel_size=3,
            padding=1
        )
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        
        # Initialize classification bias for focal loss
        prior = 0.01
        nn.init.constant_(self.cls_head.bias, -np.log((1 - prior) / prior))
    
    def forward(self, features: List[torch.Tensor]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """
        Apply detection head to pyramid features.
        
        Args:
            features: List of FPN features
            
        Returns:
            Tuple of (classifications, regressions) for each level
        """
        cls_outputs = []
        reg_outputs = []
        
        for feature in features:
            x = self.conv_layers(feature)
            cls_outputs.append(self.cls_head(x))
            reg_outputs.append(self.reg_head(x))
        
        return cls_outputs, reg_outputs


class FPNDetector(DetectionModel):
    """
    FPN-based Object Detector
    
    Feature Pyramid Network detector with ResNet backbone for
    multi-scale object detection.
    
    Example:
        >>> detector = FPNDetector(
        ...     num_classes=80,
        ...     pretrained_backbone=True
        ... )
        >>> results = detector.predict(image)
    """
    
    def __init__(
        self,
        num_classes: int = 80,
        pretrained_backbone: bool = True,
        fpn_channels: int = 256,
        conf_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        input_size: Tuple[int, int] = (800, 800),
        device: Optional[str] = None,
    ):
        """
        Initialize FPN detector.
        
        Args:
            num_classes: Number of detection classes
            pretrained_backbone: Use pretrained ResNet backbone
            fpn_channels: Number of FPN feature channels
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            input_size: Input image size (height, width)
            device: Device to run inference on
        """
        super().__init__(
            name="FPN-ResNet50",
            num_classes=num_classes,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            device=device,
        )
        
        self.input_size = input_size
        self.fpn_channels = fpn_channels
        
        # Backbone
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained_backbone else None
        backbone = resnet50(weights=weights)
        
        # Extract backbone layers
        self.layer1 = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
        )
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        
        # FPN neck
        in_channels_list = [256, 512, 1024, 2048]
        self.fpn = FPNNeck(in_channels_list, fpn_channels)
        
        # Detection head
        self.head = FPNHead(fpn_channels, num_classes)
        
        # Anchor generator settings
        self.anchor_scales = [32, 64, 128, 256, 512]
        self.anchor_ratios = [0.5, 1.0, 2.0]
        
        # Move to device
        self.to(self.device)
        self.eval()
        
        logger.info(f"FPN Detector initialized on {self.device}")
    
    def _extract_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Extract multi-scale features from backbone."""
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        
        return [c2, c3, c4, c5]
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for detection.
        
        Args:
            x: Input tensor of shape (N, 3, H, W)
            
        Returns:
            Tuple of (boxes, scores, labels) tensors
        """
        # Extract backbone features
        backbone_features = self._extract_features(x)
        
        # Build feature pyramid
        fpn_features = self.fpn(backbone_features)
        
        # Apply detection head
        cls_outputs, reg_outputs = self.head(fpn_features)
        
        # Post-process outputs (simplified version)
        batch_size = x.shape[0]
        all_boxes = []
        all_scores = []
        all_labels = []
        
        for cls_out, reg_out in zip(cls_outputs, reg_outputs):
            # Reshape outputs
            cls_out = cls_out.permute(0, 2, 3, 1).reshape(batch_size, -1, self.num_classes)
            reg_out = reg_out.permute(0, 2, 3, 1).reshape(batch_size, -1, 4)
            
            # Apply sigmoid for classification
            scores = torch.sigmoid(cls_out)
            
            # Get max scores and labels
            max_scores, labels = scores.max(dim=-1)
            
            all_scores.append(max_scores)
            all_labels.append(labels)
            all_boxes.append(reg_out)
        
        # Concatenate all levels
        boxes = torch.cat(all_boxes, dim=1)
        scores = torch.cat(all_scores, dim=1)
        labels = torch.cat(all_labels, dim=1)
        
        return boxes[0], scores[0], labels[0]
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for FPN inference.
        
        Args:
            image: Input image (H, W, C) in BGR format
            
        Returns:
            Preprocessed tensor (1, 3, H, W)
        """
        # Resize
        target_h, target_w = self.input_size
        resized = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        normalized = (rgb / 255.0 - mean) / std
        
        # Convert to tensor
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).float()
        
        return tensor.unsqueeze(0)
    
    def postprocess(
        self,
        output: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> List[Dict[str, Any]]:
        """
        Postprocess FPN output.
        
        Args:
            output: Tuple of (boxes, scores, labels)
            
        Returns:
            List of detection dictionaries
        """
        boxes, scores, labels = output
        
        # Filter by confidence
        mask = scores >= self.conf_threshold
        boxes = boxes[mask]
        scores = scores[mask]
        labels = labels[mask]
        
        # Apply NMS
        if len(boxes) > 0:
            keep = box_ops.nms(boxes, scores, self.iou_threshold)
            boxes = boxes[keep]
            scores = scores[keep]
            labels = labels[keep]
        
        detections = []
        for i in range(len(boxes)):
            detections.append({
                "bbox": boxes[i].cpu().numpy().tolist(),
                "score": float(scores[i].cpu()),
                "class_id": int(labels[i].cpu()),
                "class_name": f"class_{int(labels[i].cpu())}",
            })
        
        return detections
    
    def predict(self, image: Union[np.ndarray, str, Path]) -> List[Dict[str, Any]]:
        """
        Run detection on image.
        
        Args:
            image: Input image (array or path)
            
        Returns:
            List of detection results
        """
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
        
        self.eval()
        with torch.no_grad():
            input_tensor = self.preprocess(image)
            input_tensor = input_tensor.to(self.device)
            
            output = self.forward(input_tensor)
            detections = self.postprocess(output)
        
        return detections

