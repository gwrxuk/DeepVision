"""
ResNet Classification Model

Implements ResNet for image classification with residual learning.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    resnet18, resnet34, resnet50, resnet101, resnet152,
    ResNet18_Weights, ResNet34_Weights, ResNet50_Weights,
    ResNet101_Weights, ResNet152_Weights,
)
from loguru import logger

from ..base import ClassificationModel


class ResNetClassifier(ClassificationModel):
    """
    ResNet Image Classifier
    
    Deep residual networks with skip connections for
    training very deep networks.
    
    Supported variants:
    - ResNet18, ResNet34 (basic blocks)
    - ResNet50, ResNet101, ResNet152 (bottleneck blocks)
    
    Example:
        >>> classifier = ResNetClassifier(
        ...     depth=50,
        ...     num_classes=1000,
        ...     pretrained=True
        ... )
        >>> predictions = classifier.predict(image)
    """
    
    MODEL_MAP = {
        18: (resnet18, ResNet18_Weights.IMAGENET1K_V1),
        34: (resnet34, ResNet34_Weights.IMAGENET1K_V1),
        50: (resnet50, ResNet50_Weights.IMAGENET1K_V2),
        101: (resnet101, ResNet101_Weights.IMAGENET1K_V2),
        152: (resnet152, ResNet152_Weights.IMAGENET1K_V2),
    }
    
    def __init__(
        self,
        depth: int = 50,
        num_classes: int = 1000,
        pretrained: bool = True,
        input_size: Tuple[int, int] = (224, 224),
        device: Optional[str] = None,
    ):
        """
        Initialize ResNet classifier.
        
        Args:
            depth: ResNet depth (18, 34, 50, 101, 152)
            num_classes: Number of classification classes
            pretrained: Use ImageNet pretrained weights
            input_size: Input image size
            device: Device to run inference on
        """
        if depth not in self.MODEL_MAP:
            raise ValueError(f"Invalid depth. Choose from: {list(self.MODEL_MAP.keys())}")
        
        super().__init__(
            name=f"ResNet{depth}",
            num_classes=num_classes,
            input_size=input_size,
            device=device,
        )
        
        self.depth = depth
        
        # Get model and weights
        model_fn, weights = self.MODEL_MAP[depth]
        
        # Initialize model
        if pretrained:
            self.model = model_fn(weights=weights)
        else:
            self.model = model_fn(weights=None)
        
        # Modify final layer for custom number of classes
        if num_classes != 1000:
            in_features = self.model.fc.in_features
            self.model.fc = nn.Linear(in_features, num_classes)
        
        # Move to device
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # ImageNet normalization
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])
        
        logger.info(f"ResNet{depth} initialized on {self.device}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for classification.
        
        Args:
            x: Input tensor of shape (N, 3, H, W)
            
        Returns:
            Class logits of shape (N, num_classes)
        """
        return self.model(x)
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for ResNet inference.
        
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
        normalized = (rgb.astype(np.float32) / 255.0 - self.mean) / self.std
        
        # Convert to tensor
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).float()
        
        return tensor.unsqueeze(0)
    
    def postprocess(self, output: torch.Tensor) -> Dict[str, Any]:
        """
        Postprocess ResNet output.
        
        Args:
            output: Model output logits
            
        Returns:
            Dictionary with predictions
        """
        probs = F.softmax(output, dim=1)
        top_probs, top_indices = torch.topk(probs, k=min(5, self.num_classes), dim=1)
        
        result = {
            "top_class": int(top_indices[0, 0].cpu()),
            "top_prob": float(top_probs[0, 0].cpu()),
            "predictions": [
                {
                    "class_id": int(top_indices[0, i].cpu()),
                    "probability": float(top_probs[0, i].cpu()),
                }
                for i in range(top_probs.shape[1])
            ],
        }
        
        return result
    
    def predict(
        self,
        image: Union[np.ndarray, str, Path],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """
        Run classification on image.
        
        Args:
            image: Input image (array or path)
            top_k: Number of top predictions to return
            
        Returns:
            Dictionary with predictions
        """
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
        
        self.model.eval()
        with torch.no_grad():
            input_tensor = self.preprocess(image).to(self.device)
            logits = self.forward(input_tensor)
            
            probs = F.softmax(logits, dim=1)
            top_probs, top_indices = torch.topk(probs, k=min(top_k, self.num_classes), dim=1)
            
            result = {
                "top_class": int(top_indices[0, 0].cpu()),
                "top_prob": float(top_probs[0, 0].cpu()),
                "predictions": [
                    {
                        "class_id": int(top_indices[0, i].cpu()),
                        "probability": float(top_probs[0, i].cpu()),
                    }
                    for i in range(top_probs.shape[1])
                ],
            }
        
        return result
    
    def get_features(
        self,
        image: np.ndarray,
    ) -> np.ndarray:
        """
        Extract feature embeddings before final classifier.
        
        Args:
            image: Input image
            
        Returns:
            Feature vector
        """
        # Hook to capture features
        features = []
        
        def hook(module, input, output):
            features.append(output)
        
        # Register hook on avgpool
        handle = self.model.avgpool.register_forward_hook(hook)
        
        self.model.eval()
        with torch.no_grad():
            input_tensor = self.preprocess(image).to(self.device)
            _ = self.forward(input_tensor)
        
        handle.remove()
        
        return features[0].flatten(1).cpu().numpy().squeeze()
    
    def freeze_backbone(self) -> None:
        """Freeze all layers except the final classifier."""
        for param in self.model.parameters():
            param.requires_grad = False
        
        for param in self.model.fc.parameters():
            param.requires_grad = True
        
        logger.info("Backbone frozen, classifier trainable")
    
    def unfreeze_all(self) -> None:
        """Unfreeze all layers for full fine-tuning."""
        for param in self.model.parameters():
            param.requires_grad = True
        
        logger.info("All layers unfrozen")

