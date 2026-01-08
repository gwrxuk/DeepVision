"""
EfficientNet Classification Model

Implements EfficientNet for efficient and accurate image classification.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    logger.warning("timm not available. Install with: pip install timm")

from ..base import ClassificationModel


class EfficientNetClassifier(ClassificationModel):
    """
    EfficientNet Image Classifier
    
    Compound scaling for balanced depth, width, and resolution.
    Supports EfficientNet-B0 through B7 and EfficientNetV2 variants.
    
    Example:
        >>> classifier = EfficientNetClassifier(
        ...     model_name="efficientnet_b3",
        ...     num_classes=1000,
        ...     pretrained=True
        ... )
        >>> predictions = classifier.predict(image)
    """
    
    SUPPORTED_MODELS = [
        "efficientnet_b0", "efficientnet_b1", "efficientnet_b2", "efficientnet_b3",
        "efficientnet_b4", "efficientnet_b5", "efficientnet_b6", "efficientnet_b7",
        "efficientnetv2_s", "efficientnetv2_m", "efficientnetv2_l",
    ]
    
    INPUT_SIZES = {
        "efficientnet_b0": (224, 224),
        "efficientnet_b1": (240, 240),
        "efficientnet_b2": (260, 260),
        "efficientnet_b3": (300, 300),
        "efficientnet_b4": (380, 380),
        "efficientnet_b5": (456, 456),
        "efficientnet_b6": (528, 528),
        "efficientnet_b7": (600, 600),
        "efficientnetv2_s": (384, 384),
        "efficientnetv2_m": (480, 480),
        "efficientnetv2_l": (480, 480),
    }
    
    def __init__(
        self,
        model_name: str = "efficientnet_b3",
        num_classes: int = 1000,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        input_size: Optional[Tuple[int, int]] = None,
        device: Optional[str] = None,
    ):
        """
        Initialize EfficientNet classifier.
        
        Args:
            model_name: EfficientNet variant name
            num_classes: Number of classification classes
            pretrained: Use ImageNet pretrained weights
            dropout_rate: Dropout rate before classifier
            input_size: Input image size (auto-set if None)
            device: Device to run inference on
        """
        if not TIMM_AVAILABLE:
            raise ImportError("timm is required. Install with: pip install timm")
        
        if model_name not in self.SUPPORTED_MODELS:
            raise ValueError(f"Invalid model. Choose from: {self.SUPPORTED_MODELS}")
        
        input_size = input_size or self.INPUT_SIZES.get(model_name, (224, 224))
        
        super().__init__(
            name=model_name,
            num_classes=num_classes,
            input_size=input_size,
            device=device,
        )
        
        self.model_name = model_name
        self.dropout_rate = dropout_rate
        
        # Initialize model from timm
        self.model = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=dropout_rate,
        )
        
        # Move to device
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Get preprocessing config from timm
        self.data_config = timm.data.resolve_model_data_config(self.model)
        
        logger.info(f"EfficientNet ({model_name}) initialized on {self.device}")
    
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
        Preprocess image for EfficientNet inference.
        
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
        
        # Normalize using timm config
        mean = np.array(self.data_config.get('mean', [0.485, 0.456, 0.406]))
        std = np.array(self.data_config.get('std', [0.229, 0.224, 0.225]))
        normalized = (rgb.astype(np.float32) / 255.0 - mean) / std
        
        # Convert to tensor
        tensor = torch.from_numpy(normalized).permute(2, 0, 1).float()
        
        return tensor.unsqueeze(0)
    
    def postprocess(self, output: torch.Tensor) -> Dict[str, Any]:
        """
        Postprocess EfficientNet output.
        
        Args:
            output: Model output logits
            
        Returns:
            Dictionary with predictions
        """
        # Apply softmax
        probs = F.softmax(output, dim=1)
        
        # Get top-5 predictions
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
            input_tensor = self.preprocess(image)
            input_tensor = input_tensor.to(self.device)
            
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
    
    def predict_batch(
        self,
        images: List[np.ndarray],
        batch_size: int = 32,
    ) -> List[Dict[str, Any]]:
        """
        Run classification on batch of images.
        
        Args:
            images: List of input images
            batch_size: Batch size for inference
            
        Returns:
            List of prediction dictionaries
        """
        all_results = []
        
        self.model.eval()
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch_images = images[i:i + batch_size]
                
                # Preprocess batch
                batch_tensors = torch.cat(
                    [self.preprocess(img) for img in batch_images],
                    dim=0
                ).to(self.device)
                
                # Forward pass
                logits = self.forward(batch_tensors)
                probs = F.softmax(logits, dim=1)
                
                # Process each prediction
                for j in range(probs.shape[0]):
                    top_probs, top_indices = torch.topk(probs[j], k=5)
                    result = {
                        "top_class": int(top_indices[0].cpu()),
                        "top_prob": float(top_probs[0].cpu()),
                        "predictions": [
                            {
                                "class_id": int(top_indices[k].cpu()),
                                "probability": float(top_probs[k].cpu()),
                            }
                            for k in range(len(top_probs))
                        ],
                    }
                    all_results.append(result)
        
        return all_results
    
    def get_features(
        self,
        image: np.ndarray,
        layer: str = "avgpool",
    ) -> np.ndarray:
        """
        Extract feature embeddings from image.
        
        Args:
            image: Input image
            layer: Layer to extract features from
            
        Returns:
            Feature vector
        """
        self.model.eval()
        with torch.no_grad():
            input_tensor = self.preprocess(image).to(self.device)
            
            # Forward features only (no classifier)
            features = self.model.forward_features(input_tensor)
            
            # Global average pooling
            if features.dim() == 4:
                features = F.adaptive_avg_pool2d(features, 1).flatten(1)
            
            return features.cpu().numpy().squeeze()

