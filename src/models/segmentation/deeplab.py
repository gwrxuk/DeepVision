"""
DeepLabV3 Semantic Segmentation Model

Implements DeepLabV3 with atrous spatial pyramid pooling (ASPP)
for multi-scale context aggregation.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.segmentation import (
    deeplabv3_resnet50,
    deeplabv3_resnet101,
    deeplabv3_mobilenet_v3_large,
    DeepLabV3_ResNet50_Weights,
    DeepLabV3_ResNet101_Weights,
    DeepLabV3_MobileNet_V3_Large_Weights,
)
from loguru import logger

from ..base import SegmentationModel


class DeepLabV3(SegmentationModel):
    """
    DeepLabV3 Semantic Segmentation Model
    
    Uses atrous (dilated) convolutions and ASPP module for
    multi-scale feature extraction.
    
    Supported backbones:
    - ResNet50
    - ResNet101
    - MobileNetV3-Large
    
    Example:
        >>> model = DeepLabV3(
        ...     backbone="resnet101",
        ...     num_classes=21,
        ...     pretrained=True
        ... )
        >>> mask = model.predict(image)
    """
    
    BACKBONE_MAP = {
        "resnet50": (deeplabv3_resnet50, DeepLabV3_ResNet50_Weights.DEFAULT),
        "resnet101": (deeplabv3_resnet101, DeepLabV3_ResNet101_Weights.DEFAULT),
        "mobilenet_v3": (deeplabv3_mobilenet_v3_large, DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT),
    }
    
    def __init__(
        self,
        backbone: str = "resnet101",
        num_classes: int = 21,
        pretrained: bool = True,
        aux_loss: bool = True,
        input_size: Tuple[int, int] = (520, 520),
        device: Optional[str] = None,
    ):
        """
        Initialize DeepLabV3 model.
        
        Args:
            backbone: Backbone network name
            num_classes: Number of segmentation classes
            pretrained: Use pretrained COCO weights
            aux_loss: Use auxiliary loss (for training)
            input_size: Expected input size (height, width)
            device: Device to run inference on
        """
        if backbone not in self.BACKBONE_MAP:
            raise ValueError(f"Invalid backbone. Choose from: {list(self.BACKBONE_MAP.keys())}")
        
        super().__init__(
            name=f"DeepLabV3-{backbone}",
            num_classes=num_classes,
            input_size=input_size,
            device=device,
        )
        
        self.backbone_name = backbone
        self.aux_loss = aux_loss
        
        # Get model constructor and weights
        model_fn, weights = self.BACKBONE_MAP[backbone]
        
        # Initialize model
        if pretrained:
            self.model = model_fn(weights=weights, aux_loss=aux_loss)
        else:
            self.model = model_fn(weights=None, aux_loss=aux_loss)
        
        # Modify classifier for custom number of classes if needed
        if num_classes != 21:  # COCO-stuff has 21 classes
            in_channels = self.model.classifier[-1].in_channels
            self.model.classifier[-1] = nn.Conv2d(in_channels, num_classes, 1)
            
            if aux_loss:
                in_channels_aux = self.model.aux_classifier[-1].in_channels
                self.model.aux_classifier[-1] = nn.Conv2d(in_channels_aux, num_classes, 1)
        
        # Move to device
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # VOC/COCO class names for pretrained model
        self.class_names = self._get_voc_classes()
        
        logger.info(f"DeepLabV3 ({backbone}) initialized on {self.device}")
    
    def _get_voc_classes(self) -> List[str]:
        """Get VOC class names."""
        return [
            'background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
            'bus', 'car', 'cat', 'chair', 'cow', 'diningtable', 'dog',
            'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa',
            'train', 'tvmonitor'
        ]
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for segmentation.
        
        Args:
            x: Input tensor of shape (N, 3, H, W)
            
        Returns:
            Segmentation logits of shape (N, num_classes, H, W)
        """
        output = self.model(x)
        return output['out']
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for DeepLabV3 inference.
        
        Args:
            image: Input image (H, W, C) in BGR format
            
        Returns:
            Preprocessed tensor (1, 3, H, W)
        """
        # Store original size
        self._original_size = image.shape[:2]
        
        # Resize
        target_h, target_w = self.input_size
        resized = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        normalized = (rgb.astype(np.float32) / 255.0 - mean) / std
        
        # Convert to tensor
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).float()
        
        return tensor.unsqueeze(0)
    
    def postprocess(self, output: torch.Tensor) -> np.ndarray:
        """
        Postprocess DeepLabV3 output to segmentation mask.
        
        Args:
            output: Model output logits
            
        Returns:
            Segmentation mask
        """
        # Get class predictions
        mask = torch.argmax(output, dim=1).squeeze().cpu().numpy().astype(np.uint8)
        
        # Resize back to original size
        if hasattr(self, '_original_size'):
            mask = cv2.resize(
                mask,
                (self._original_size[1], self._original_size[0]),
                interpolation=cv2.INTER_NEAREST
            )
        
        return mask
    
    def predict(
        self,
        image: Union[np.ndarray, str, Path],
        return_probs: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Run segmentation on image.
        
        Args:
            image: Input image (array or path)
            return_probs: Return class probabilities
            
        Returns:
            Segmentation mask or (mask, probabilities)
        """
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
        
        self.model.eval()
        with torch.no_grad():
            input_tensor = self.preprocess(image)
            input_tensor = input_tensor.to(self.device)
            
            logits = self.forward(input_tensor)
            mask = self.postprocess(logits)
            
            if return_probs:
                probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()
                if hasattr(self, '_original_size'):
                    probs_resized = np.zeros((
                        self.num_classes,
                        self._original_size[0],
                        self._original_size[1]
                    ))
                    for c in range(self.num_classes):
                        probs_resized[c] = cv2.resize(
                            probs[c],
                            (self._original_size[1], self._original_size[0]),
                            interpolation=cv2.INTER_LINEAR
                        )
                    probs = probs_resized
                return mask, probs
        
        return mask
    
    def get_class_name(self, class_id: int) -> str:
        """Get class name from class ID."""
        if class_id < len(self.class_names):
            return self.class_names[class_id]
        return f"class_{class_id}"
    
    def set_class_names(self, class_names: List[str]) -> None:
        """Set custom class names."""
        self.class_names = class_names

