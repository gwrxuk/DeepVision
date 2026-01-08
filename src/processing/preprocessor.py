"""
Image Preprocessing

Standard preprocessing pipelines for computer vision models.
"""

from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass

import cv2
import numpy as np
from loguru import logger


@dataclass
class PreprocessConfig:
    """Configuration for image preprocessing."""
    input_size: Tuple[int, int] = (640, 640)
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    normalize: bool = True
    to_rgb: bool = True
    letterbox: bool = True
    letterbox_color: Tuple[int, int, int] = (114, 114, 114)


class Preprocessor:
    """
    Image Preprocessor
    
    Handles common preprocessing operations for computer vision models.
    
    Example:
        >>> preprocessor = Preprocessor(
        ...     input_size=(640, 640),
        ...     normalize=True
        ... )
        >>> tensor, meta = preprocessor.process(image)
    """
    
    def __init__(
        self,
        input_size: Tuple[int, int] = (640, 640),
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        normalize: bool = True,
        to_rgb: bool = True,
        letterbox: bool = True,
        letterbox_color: Tuple[int, int, int] = (114, 114, 114),
    ):
        """
        Initialize preprocessor.
        
        Args:
            input_size: Target input size (height, width)
            mean: Normalization mean (RGB)
            std: Normalization std (RGB)
            normalize: Apply normalization
            to_rgb: Convert BGR to RGB
            letterbox: Use letterbox resizing (preserve aspect ratio)
            letterbox_color: Letterbox padding color
        """
        self.config = PreprocessConfig(
            input_size=input_size,
            mean=mean,
            std=std,
            normalize=normalize,
            to_rgb=to_rgb,
            letterbox=letterbox,
            letterbox_color=letterbox_color,
        )
        
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
    
    def process(
        self,
        image: np.ndarray,
    ) -> Tuple[np.ndarray, Dict]:
        """
        Process image for model input.
        
        Args:
            image: Input image (H, W, C) in BGR format
            
        Returns:
            Tuple of (processed array, metadata dict)
        """
        original_shape = image.shape[:2]
        
        # Resize
        if self.config.letterbox:
            resized, scale, padding = self.letterbox_resize(
                image,
                self.config.input_size,
                self.config.letterbox_color,
            )
        else:
            resized = cv2.resize(
                image,
                (self.config.input_size[1], self.config.input_size[0]),
                interpolation=cv2.INTER_LINEAR,
            )
            scale = (
                self.config.input_size[1] / original_shape[1],
                self.config.input_size[0] / original_shape[0],
            )
            padding = (0, 0)
        
        # Convert to RGB
        if self.config.to_rgb:
            resized = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # To float
        processed = resized.astype(np.float32) / 255.0
        
        # Normalize
        if self.config.normalize:
            processed = (processed - self.mean) / self.std
        
        # Transpose to CHW
        processed = np.transpose(processed, (2, 0, 1))
        
        # Add batch dimension
        processed = np.expand_dims(processed, 0)
        
        # Ensure contiguous
        processed = np.ascontiguousarray(processed)
        
        metadata = {
            "original_shape": original_shape,
            "scale": scale,
            "padding": padding,
            "input_size": self.config.input_size,
        }
        
        return processed, metadata
    
    def letterbox_resize(
        self,
        image: np.ndarray,
        target_size: Tuple[int, int],
        color: Tuple[int, int, int] = (114, 114, 114),
    ) -> Tuple[np.ndarray, Tuple[float, float], Tuple[int, int]]:
        """
        Resize image with letterboxing to preserve aspect ratio.
        
        Args:
            image: Input image
            target_size: Target size (height, width)
            color: Padding color
            
        Returns:
            Tuple of (resized image, scale factors, padding offsets)
        """
        h, w = image.shape[:2]
        target_h, target_w = target_size
        
        # Calculate scale
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        # Resize
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Calculate padding
        pad_w = (target_w - new_w) // 2
        pad_h = (target_h - new_h) // 2
        
        # Apply padding
        padded = cv2.copyMakeBorder(
            resized,
            pad_h, target_h - new_h - pad_h,
            pad_w, target_w - new_w - pad_w,
            cv2.BORDER_CONSTANT,
            value=color,
        )
        
        return padded, (scale, scale), (pad_w, pad_h)
    
    def process_batch(
        self,
        images: List[np.ndarray],
    ) -> Tuple[np.ndarray, List[Dict]]:
        """
        Process batch of images.
        
        Args:
            images: List of input images
            
        Returns:
            Tuple of (batch array, list of metadata dicts)
        """
        processed_list = []
        metadata_list = []
        
        for image in images:
            processed, metadata = self.process(image)
            processed_list.append(processed)
            metadata_list.append(metadata)
        
        batch = np.concatenate(processed_list, axis=0)
        
        return batch, metadata_list
    
    @staticmethod
    def load_image(path: str) -> np.ndarray:
        """Load image from file."""
        image = cv2.imread(path)
        if image is None:
            raise ValueError(f"Failed to load image: {path}")
        return image
    
    @staticmethod
    def decode_image(data: bytes) -> np.ndarray:
        """Decode image from bytes."""
        nparr = np.frombuffer(data, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Failed to decode image")
        return image

