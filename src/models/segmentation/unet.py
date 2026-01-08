"""
U-Net Semantic Segmentation Model

Implements U-Net architecture for semantic segmentation with
encoder-decoder structure and skip connections.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from ..base import SegmentationModel


class DoubleConv(nn.Module):
    """Double convolution block: (Conv2d -> BN -> ReLU) * 2"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        mid_channels: Optional[int] = None,
    ):
        super().__init__()
        mid_channels = mid_channels or out_channels
        
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv with skip connection"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bilinear: bool = True,
    ):
        super().__init__()
        
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(
                in_channels, in_channels // 2, kernel_size=2, stride=2
            )
            self.conv = DoubleConv(in_channels, out_channels)
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        
        # Handle size mismatch
        diff_y = x2.size()[2] - x1.size()[2]
        diff_x = x2.size()[3] - x1.size()[3]
        
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                       diff_y // 2, diff_y - diff_y // 2])
        
        # Concatenate skip connection
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    """Output convolution"""
    
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UNet(SegmentationModel):
    """
    U-Net Semantic Segmentation Model
    
    Encoder-decoder architecture with skip connections for
    precise segmentation at multiple scales.
    
    Architecture:
    - Encoder: 4 downsampling blocks
    - Bottleneck: 1 conv block
    - Decoder: 4 upsampling blocks with skip connections
    
    Example:
        >>> model = UNet(
        ...     num_classes=2,
        ...     in_channels=3,
        ...     input_size=(512, 512)
        ... )
        >>> mask = model.predict(image)
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        in_channels: int = 3,
        base_features: int = 64,
        bilinear: bool = True,
        input_size: Tuple[int, int] = (512, 512),
        pretrained: bool = False,
        device: Optional[str] = None,
    ):
        """
        Initialize U-Net model.
        
        Args:
            num_classes: Number of segmentation classes
            in_channels: Number of input channels (3 for RGB)
            base_features: Base number of features in first layer
            bilinear: Use bilinear upsampling (vs transposed conv)
            input_size: Expected input size (height, width)
            pretrained: Use pretrained weights
            device: Device to run inference on
        """
        super().__init__(
            name="UNet",
            num_classes=num_classes,
            input_size=input_size,
            device=device,
        )
        
        self.in_channels = in_channels
        self.base_features = base_features
        self.bilinear = bilinear
        
        factor = 2 if bilinear else 1
        
        # Encoder
        self.inc = DoubleConv(in_channels, base_features)
        self.down1 = Down(base_features, base_features * 2)
        self.down2 = Down(base_features * 2, base_features * 4)
        self.down3 = Down(base_features * 4, base_features * 8)
        self.down4 = Down(base_features * 8, base_features * 16 // factor)
        
        # Decoder
        self.up1 = Up(base_features * 16, base_features * 8 // factor, bilinear)
        self.up2 = Up(base_features * 8, base_features * 4 // factor, bilinear)
        self.up3 = Up(base_features * 4, base_features * 2 // factor, bilinear)
        self.up4 = Up(base_features * 2, base_features, bilinear)
        
        # Output
        self.outc = OutConv(base_features, num_classes)
        
        # Move to device
        self.to(self.device)
        self.eval()
        
        logger.info(f"U-Net initialized with {num_classes} classes on {self.device}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for segmentation.
        
        Args:
            x: Input tensor of shape (N, C, H, W)
            
        Returns:
            Segmentation logits of shape (N, num_classes, H, W)
        """
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # Decoder with skip connections
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        
        # Output
        logits = self.outc(x)
        
        return logits
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for U-Net inference.
        
        Args:
            image: Input image (H, W, C) in BGR format
            
        Returns:
            Preprocessed tensor (1, C, H, W)
        """
        # Store original size for postprocessing
        self._original_size = image.shape[:2]
        
        # Resize to input size
        target_h, target_w = self.input_size
        resized = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        
        # Normalize to [0, 1]
        normalized = rgb.astype(np.float32) / 255.0
        
        # Standardize (ImageNet mean/std)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        standardized = (normalized - mean) / std
        
        # Convert to tensor
        tensor = torch.from_numpy(standardized).permute(2, 0, 1).float()
        
        return tensor.unsqueeze(0)
    
    def postprocess(self, output: torch.Tensor) -> np.ndarray:
        """
        Postprocess U-Net output to segmentation mask.
        
        Args:
            output: Model output logits (N, num_classes, H, W)
            
        Returns:
            Segmentation mask (H, W) with class indices
        """
        # Get class predictions
        if self.num_classes == 1:
            # Binary segmentation
            mask = torch.sigmoid(output) > 0.5
        else:
            # Multi-class segmentation
            mask = torch.argmax(output, dim=1)
        
        mask = mask.squeeze().cpu().numpy().astype(np.uint8)
        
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
        
        self.eval()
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
    
    def predict_batch(
        self,
        images: List[np.ndarray],
        batch_size: int = 8,
    ) -> List[np.ndarray]:
        """
        Run segmentation on batch of images.
        
        Args:
            images: List of input images
            batch_size: Batch size for inference
            
        Returns:
            List of segmentation masks
        """
        all_masks = []
        
        self.eval()
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch_images = images[i:i + batch_size]
                
                # Preprocess batch
                batch_tensors = []
                original_sizes = []
                for img in batch_images:
                    original_sizes.append(img.shape[:2])
                    tensor = self.preprocess(img)
                    batch_tensors.append(tensor)
                
                batch = torch.cat(batch_tensors, dim=0).to(self.device)
                
                # Forward pass
                logits = self.forward(batch)
                
                # Postprocess each
                for j, (logit, orig_size) in enumerate(zip(logits, original_sizes)):
                    if self.num_classes == 1:
                        mask = (torch.sigmoid(logit) > 0.5).squeeze().cpu().numpy()
                    else:
                        mask = torch.argmax(logit, dim=0).cpu().numpy()
                    
                    mask = mask.astype(np.uint8)
                    mask = cv2.resize(
                        mask,
                        (orig_size[1], orig_size[0]),
                        interpolation=cv2.INTER_NEAREST
                    )
                    all_masks.append(mask)
        
        return all_masks
    
    def visualize_prediction(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        alpha: float = 0.5,
        colors: Optional[List[Tuple[int, int, int]]] = None,
    ) -> np.ndarray:
        """
        Visualize segmentation result overlaid on image.
        
        Args:
            image: Original input image
            mask: Segmentation mask
            alpha: Overlay transparency
            colors: List of BGR colors for each class
            
        Returns:
            Visualization image
        """
        if colors is None:
            # Generate random colors for each class
            np.random.seed(42)
            colors = [tuple(map(int, np.random.randint(0, 255, 3))) for _ in range(self.num_classes)]
            colors[0] = (0, 0, 0)  # Background is black
        
        # Create colored mask
        colored_mask = np.zeros_like(image)
        for class_id in range(self.num_classes):
            colored_mask[mask == class_id] = colors[class_id]
        
        # Blend with original image
        visualization = cv2.addWeighted(image, 1 - alpha, colored_mask, alpha, 0)
        
        return visualization

