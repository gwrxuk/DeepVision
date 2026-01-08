"""
Base Model Classes

Abstract base classes and common functionality for all DeepVision models.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from loguru import logger


class BaseModel(nn.Module, ABC):
    """
    Abstract base class for all DeepVision models.
    
    Provides common functionality for model initialization, weight loading,
    device management, and inference.
    """
    
    def __init__(
        self,
        name: str,
        num_classes: int,
        pretrained: bool = True,
        device: Optional[str] = None,
    ):
        super().__init__()
        self.name = name
        self.num_classes = num_classes
        self.pretrained = pretrained
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Initializing {name} with {num_classes} classes on {self._device}")
    
    @property
    def device(self) -> torch.device:
        """Get the device the model is on."""
        return torch.device(self._device)
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> Any:
        """Forward pass of the model."""
        pass
    
    @abstractmethod
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """Preprocess input image for inference."""
        pass
    
    @abstractmethod
    def postprocess(self, output: Any) -> Any:
        """Postprocess model output."""
        pass
    
    def predict(self, image: np.ndarray) -> Any:
        """
        Run full inference pipeline on an image.
        
        Args:
            image: Input image as numpy array (H, W, C) in BGR format
            
        Returns:
            Processed prediction results
        """
        self.eval()
        with torch.no_grad():
            # Preprocess
            input_tensor = self.preprocess(image)
            input_tensor = input_tensor.to(self.device)
            
            # Forward pass
            output = self.forward(input_tensor)
            
            # Postprocess
            result = self.postprocess(output)
            
        return result
    
    def load_weights(self, weights_path: Union[str, Path]) -> None:
        """
        Load model weights from file.
        
        Args:
            weights_path: Path to weights file (.pt, .pth)
        """
        weights_path = Path(weights_path)
        if not weights_path.exists():
            raise FileNotFoundError(f"Weights file not found: {weights_path}")
        
        logger.info(f"Loading weights from {weights_path}")
        state_dict = torch.load(weights_path, map_location=self.device)
        
        # Handle different checkpoint formats
        if "model" in state_dict:
            state_dict = state_dict["model"]
        elif "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        
        self.load_state_dict(state_dict, strict=False)
        logger.info("Weights loaded successfully")
    
    def save_weights(self, save_path: Union[str, Path]) -> None:
        """
        Save model weights to file.
        
        Args:
            save_path: Path to save weights file
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        torch.save(self.state_dict(), save_path)
        logger.info(f"Weights saved to {save_path}")
    
    def to_device(self, device: str) -> "BaseModel":
        """Move model to specified device."""
        self._device = device
        return self.to(device)
    
    def get_num_parameters(self, trainable_only: bool = False) -> int:
        """Get number of parameters in the model."""
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
    
    def summary(self) -> Dict[str, Any]:
        """Get model summary."""
        return {
            "name": self.name,
            "num_classes": self.num_classes,
            "device": str(self.device),
            "total_params": self.get_num_parameters(),
            "trainable_params": self.get_num_parameters(trainable_only=True),
        }


class DetectionModel(BaseModel):
    """Base class for object detection models."""
    
    def __init__(
        self,
        name: str,
        num_classes: int,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        **kwargs,
    ):
        super().__init__(name, num_classes, **kwargs)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass returning bounding boxes, scores, and class predictions.
        
        Returns:
            boxes: Tensor of shape (N, 4) with [x1, y1, x2, y2] format
            scores: Tensor of shape (N,) with confidence scores
            labels: Tensor of shape (N,) with class labels
        """
        pass


class SegmentationModel(BaseModel):
    """Base class for semantic/instance segmentation models."""
    
    def __init__(
        self,
        name: str,
        num_classes: int,
        input_size: Tuple[int, int] = (512, 512),
        **kwargs,
    ):
        super().__init__(name, num_classes, **kwargs)
        self.input_size = input_size
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning segmentation mask.
        
        Returns:
            mask: Tensor of shape (N, num_classes, H, W)
        """
        pass


class ClassificationModel(BaseModel):
    """Base class for image classification models."""
    
    def __init__(
        self,
        name: str,
        num_classes: int,
        input_size: Tuple[int, int] = (224, 224),
        **kwargs,
    ):
        super().__init__(name, num_classes, **kwargs)
        self.input_size = input_size
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning class logits.
        
        Returns:
            logits: Tensor of shape (N, num_classes)
        """
        pass

