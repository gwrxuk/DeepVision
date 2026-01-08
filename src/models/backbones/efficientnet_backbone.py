"""
EfficientNet Backbone for Feature Extraction

Provides EfficientNet as a feature extractor backbone for detection
and segmentation models.
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from loguru import logger

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


class EfficientNetBackbone(nn.Module):
    """
    EfficientNet Feature Extraction Backbone
    
    Extracts multi-scale features from EfficientNet for use in
    FPN, detection, and segmentation models.
    
    Example:
        >>> backbone = EfficientNetBackbone(model_name="efficientnet_b3")
        >>> features = backbone(images)  # Dict of feature maps
    """
    
    # Output channels for different EfficientNet variants at each stage
    OUT_CHANNELS = {
        "efficientnet_b0": [24, 40, 112, 320],
        "efficientnet_b1": [24, 40, 112, 320],
        "efficientnet_b2": [24, 48, 120, 352],
        "efficientnet_b3": [32, 48, 136, 384],
        "efficientnet_b4": [32, 56, 160, 448],
        "efficientnet_b5": [40, 64, 176, 512],
        "efficientnetv2_s": [48, 64, 160, 256],
        "efficientnetv2_m": [48, 80, 176, 512],
    }
    
    def __init__(
        self,
        model_name: str = "efficientnet_b3",
        pretrained: bool = True,
        frozen_stages: int = 0,
        out_indices: Optional[List[int]] = None,
    ):
        """
        Initialize EfficientNet backbone.
        
        Args:
            model_name: EfficientNet variant name
            pretrained: Use ImageNet pretrained weights
            frozen_stages: Number of stages to freeze
            out_indices: Indices of stages to return features from
        """
        super().__init__()
        
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install with: pip install timm")
        
        self.model_name = model_name
        self.out_indices = out_indices or [1, 2, 3, 4]
        
        # Load model with feature extraction
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=self.out_indices,
        )
        
        # Get output channels
        self.out_channels = self.model.feature_info.channels()
        
        # Freeze stages
        if frozen_stages > 0:
            self._freeze_stages(frozen_stages)
        
        logger.info(
            f"EfficientNet ({model_name}) backbone initialized, "
            f"out_channels: {self.out_channels}"
        )
    
    def _freeze_stages(self, num_stages: int) -> None:
        """Freeze early stages of the network."""
        # Freeze stem
        if hasattr(self.model, 'conv_stem'):
            self.model.conv_stem.requires_grad_(False)
        if hasattr(self.model, 'bn1'):
            self.model.bn1.requires_grad_(False)
        
        # Freeze blocks
        if hasattr(self.model, 'blocks'):
            for i in range(min(num_stages, len(self.model.blocks))):
                self.model.blocks[i].requires_grad_(False)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Extract multi-scale features.
        
        Args:
            x: Input tensor (N, 3, H, W)
            
        Returns:
            Dictionary of feature maps at different scales
        """
        feature_list = self.model(x)
        
        features = {}
        for i, feat in enumerate(feature_list):
            features[f'stage{self.out_indices[i]}'] = feat
        
        return features
    
    def get_out_channels(self) -> List[int]:
        """Get output channels for each returned stage."""
        return self.out_channels

