"""
ResNet Backbone for Feature Extraction

Provides ResNet as a feature extractor backbone for detection
and segmentation models.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torchvision.models import (
    resnet18, resnet34, resnet50, resnet101, resnet152,
    ResNet18_Weights, ResNet34_Weights, ResNet50_Weights,
    ResNet101_Weights, ResNet152_Weights,
)
from loguru import logger


class ResNetBackbone(nn.Module):
    """
    ResNet Feature Extraction Backbone
    
    Extracts multi-scale features from ResNet for use in
    FPN, detection, and segmentation models.
    
    Example:
        >>> backbone = ResNetBackbone(depth=50, pretrained=True)
        >>> features = backbone(images)  # Dict of feature maps
    """
    
    MODEL_MAP = {
        18: (resnet18, ResNet18_Weights.IMAGENET1K_V1, [64, 128, 256, 512]),
        34: (resnet34, ResNet34_Weights.IMAGENET1K_V1, [64, 128, 256, 512]),
        50: (resnet50, ResNet50_Weights.IMAGENET1K_V2, [256, 512, 1024, 2048]),
        101: (resnet101, ResNet101_Weights.IMAGENET1K_V2, [256, 512, 1024, 2048]),
        152: (resnet152, ResNet152_Weights.IMAGENET1K_V2, [256, 512, 1024, 2048]),
    }
    
    def __init__(
        self,
        depth: int = 50,
        pretrained: bool = True,
        frozen_stages: int = 1,
        return_layers: Optional[List[str]] = None,
    ):
        """
        Initialize ResNet backbone.
        
        Args:
            depth: ResNet depth (18, 34, 50, 101, 152)
            pretrained: Use ImageNet pretrained weights
            frozen_stages: Number of stages to freeze (0-4)
            return_layers: Layer names to return features from
        """
        super().__init__()
        
        if depth not in self.MODEL_MAP:
            raise ValueError(f"Invalid depth. Choose from: {list(self.MODEL_MAP.keys())}")
        
        model_fn, weights, self.out_channels = self.MODEL_MAP[depth]
        
        # Load pretrained model
        if pretrained:
            backbone = model_fn(weights=weights)
        else:
            backbone = model_fn(weights=None)
        
        # Extract layers
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        
        self.layer1 = backbone.layer1  # stride 4
        self.layer2 = backbone.layer2  # stride 8
        self.layer3 = backbone.layer3  # stride 16
        self.layer4 = backbone.layer4  # stride 32
        
        self.return_layers = return_layers or ['layer1', 'layer2', 'layer3', 'layer4']
        
        # Freeze stages
        self._freeze_stages(frozen_stages)
        
        logger.info(f"ResNet{depth} backbone initialized, frozen stages: {frozen_stages}")
    
    def _freeze_stages(self, num_stages: int) -> None:
        """Freeze early stages of the network."""
        if num_stages >= 1:
            self.conv1.requires_grad_(False)
            self.bn1.requires_grad_(False)
        
        frozen_layers = [self.layer1, self.layer2, self.layer3, self.layer4]
        for i in range(min(num_stages - 1, 4)):
            if i < len(frozen_layers):
                frozen_layers[i].requires_grad_(False)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract multi-scale features.
        
        Args:
            x: Input tensor (N, 3, H, W)
            
        Returns:
            Dictionary of feature maps at different scales
        """
        features = {}
        
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # Stages
        x = self.layer1(x)
        if 'layer1' in self.return_layers:
            features['layer1'] = x
        
        x = self.layer2(x)
        if 'layer2' in self.return_layers:
            features['layer2'] = x
        
        x = self.layer3(x)
        if 'layer3' in self.return_layers:
            features['layer3'] = x
        
        x = self.layer4(x)
        if 'layer4' in self.return_layers:
            features['layer4'] = x
        
        return features
    
    def get_out_channels(self) -> List[int]:
        """Get output channels for each returned layer."""
        return self.out_channels

