"""
Image Augmentation

Data augmentation utilities for training computer vision models.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import random

import cv2
import numpy as np
from loguru import logger

try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    ALBUMENTATIONS_AVAILABLE = True
except ImportError:
    ALBUMENTATIONS_AVAILABLE = False
    logger.warning("Albumentations not available. Install with: pip install albumentations")


class Augmentor:
    """
    Image Augmentor
    
    Provides common augmentation pipelines for training
    detection, segmentation, and classification models.
    
    Example:
        >>> augmentor = Augmentor.create_detection_augmentor()
        >>> augmented = augmentor(image=image, bboxes=boxes, class_labels=labels)
    """
    
    @staticmethod
    def create_detection_augmentor(
        input_size: Tuple[int, int] = (640, 640),
        p: float = 0.5,
    ) -> A.Compose:
        """
        Create augmentation pipeline for object detection.
        
        Args:
            input_size: Target image size
            p: Probability of applying each augmentation
            
        Returns:
            Albumentations Compose pipeline
        """
        if not ALBUMENTATIONS_AVAILABLE:
            raise ImportError("Albumentations required. Install with: pip install albumentations")
        
        return A.Compose([
            # Geometric transforms
            A.RandomResizedCrop(
                height=input_size[0],
                width=input_size[1],
                scale=(0.5, 1.0),
                ratio=(0.8, 1.2),
                p=0.5,
            ),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.Rotate(limit=15, p=0.3),
            A.Affine(
                scale=(0.8, 1.2),
                translate_percent=(-0.1, 0.1),
                rotate=(-10, 10),
                shear=(-5, 5),
                p=0.3,
            ),
            
            # Color transforms
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1,
                p=0.5,
            ),
            A.OneOf([
                A.GaussNoise(var_limit=(10, 50)),
                A.GaussianBlur(blur_limit=(3, 7)),
                A.MotionBlur(blur_limit=(3, 7)),
            ], p=0.3),
            
            # Resize to final size
            A.Resize(height=input_size[0], width=input_size[1]),
            
            # Normalize
            A.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
            ToTensorV2(),
        ], bbox_params=A.BboxParams(
            format='pascal_voc',
            label_fields=['class_labels'],
            min_visibility=0.3,
        ))
    
    @staticmethod
    def create_segmentation_augmentor(
        input_size: Tuple[int, int] = (512, 512),
        p: float = 0.5,
    ) -> A.Compose:
        """
        Create augmentation pipeline for segmentation.
        
        Args:
            input_size: Target image size
            p: Probability of applying each augmentation
            
        Returns:
            Albumentations Compose pipeline
        """
        if not ALBUMENTATIONS_AVAILABLE:
            raise ImportError("Albumentations required. Install with: pip install albumentations")
        
        return A.Compose([
            # Geometric transforms
            A.RandomResizedCrop(
                height=input_size[0],
                width=input_size[1],
                scale=(0.5, 1.0),
                p=0.5,
            ),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.Rotate(limit=30, p=0.3),
            A.ElasticTransform(
                alpha=120,
                sigma=6,
                p=0.2,
            ),
            A.GridDistortion(p=0.2),
            
            # Color transforms
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1,
                p=0.5,
            ),
            A.OneOf([
                A.GaussNoise(),
                A.GaussianBlur(blur_limit=(3, 5)),
            ], p=0.3),
            
            # Resize
            A.Resize(height=input_size[0], width=input_size[1]),
            
            # Normalize
            A.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
            ToTensorV2(),
        ])
    
    @staticmethod
    def create_classification_augmentor(
        input_size: Tuple[int, int] = (224, 224),
        p: float = 0.5,
    ) -> A.Compose:
        """
        Create augmentation pipeline for classification.
        
        Args:
            input_size: Target image size
            p: Probability of applying each augmentation
            
        Returns:
            Albumentations Compose pipeline
        """
        if not ALBUMENTATIONS_AVAILABLE:
            raise ImportError("Albumentations required. Install with: pip install albumentations")
        
        return A.Compose([
            # Geometric transforms
            A.RandomResizedCrop(
                height=input_size[0],
                width=input_size[1],
                scale=(0.8, 1.0),
            ),
            A.HorizontalFlip(p=0.5),
            A.Rotate(limit=15, p=0.3),
            
            # Color transforms
            A.ColorJitter(
                brightness=0.3,
                contrast=0.3,
                saturation=0.3,
                hue=0.1,
                p=0.5,
            ),
            A.OneOf([
                A.GaussNoise(),
                A.GaussianBlur(),
                A.MotionBlur(),
            ], p=0.2),
            
            # Cutout/dropout
            A.CoarseDropout(
                max_holes=8,
                max_height=int(input_size[0] * 0.1),
                max_width=int(input_size[1] * 0.1),
                p=0.3,
            ),
            
            # Normalize
            A.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
            ToTensorV2(),
        ])
    
    @staticmethod
    def create_validation_transform(
        input_size: Tuple[int, int] = (640, 640),
    ) -> A.Compose:
        """
        Create validation/test transform (no augmentation).
        
        Args:
            input_size: Target image size
            
        Returns:
            Albumentations Compose pipeline
        """
        if not ALBUMENTATIONS_AVAILABLE:
            raise ImportError("Albumentations required. Install with: pip install albumentations")
        
        return A.Compose([
            A.Resize(height=input_size[0], width=input_size[1]),
            A.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
            ToTensorV2(),
        ])


class Mosaic:
    """
    Mosaic augmentation for object detection.
    
    Combines 4 images into one, effective for detecting
    objects at various scales.
    """
    
    def __init__(
        self,
        input_size: Tuple[int, int] = (640, 640),
        p: float = 0.5,
    ):
        self.input_size = input_size
        self.p = p
    
    def __call__(
        self,
        images: List[np.ndarray],
        bboxes_list: List[np.ndarray],
        labels_list: List[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Apply mosaic augmentation.
        
        Args:
            images: List of 4 images
            bboxes_list: List of bbox arrays for each image
            labels_list: List of label arrays for each image
            
        Returns:
            Tuple of (mosaic image, combined bboxes, combined labels)
        """
        if random.random() > self.p or len(images) < 4:
            # Return first image without mosaic
            return images[0], bboxes_list[0], labels_list[0]
        
        h, w = self.input_size
        
        # Random center point
        cx = int(random.uniform(0.25, 0.75) * w)
        cy = int(random.uniform(0.25, 0.75) * h)
        
        # Create mosaic image
        mosaic = np.full((h, w, 3), 114, dtype=np.uint8)
        
        all_bboxes = []
        all_labels = []
        
        # Positions for 4 images
        positions = [
            (0, 0, cx, cy),           # top-left
            (cx, 0, w, cy),           # top-right
            (0, cy, cx, h),           # bottom-left
            (cx, cy, w, h),           # bottom-right
        ]
        
        for i, (x1, y1, x2, y2) in enumerate(positions):
            img = images[i % len(images)]
            bboxes = bboxes_list[i % len(bboxes_list)].copy()
            labels = labels_list[i % len(labels_list)]
            
            # Resize image to fit quadrant
            img_h, img_w = img.shape[:2]
            scale = min((x2 - x1) / img_w, (y2 - y1) / img_h)
            new_w, new_h = int(img_w * scale), int(img_h * scale)
            
            img_resized = cv2.resize(img, (new_w, new_h))
            
            # Place in mosaic
            px = x1 + (x2 - x1 - new_w) // 2
            py = y1 + (y2 - y1 - new_h) // 2
            
            mosaic[py:py+new_h, px:px+new_w] = img_resized
            
            # Adjust bboxes
            if len(bboxes) > 0:
                bboxes[:, [0, 2]] = bboxes[:, [0, 2]] * scale + px
                bboxes[:, [1, 3]] = bboxes[:, [1, 3]] * scale + py
                
                # Clip to image bounds
                bboxes[:, [0, 2]] = np.clip(bboxes[:, [0, 2]], 0, w)
                bboxes[:, [1, 3]] = np.clip(bboxes[:, [1, 3]], 0, h)
                
                # Filter valid boxes
                valid = (bboxes[:, 2] - bboxes[:, 0] > 1) & (bboxes[:, 3] - bboxes[:, 1] > 1)
                bboxes = bboxes[valid]
                labels = labels[valid]
                
                all_bboxes.append(bboxes)
                all_labels.append(labels)
        
        if all_bboxes:
            combined_bboxes = np.concatenate(all_bboxes, axis=0)
            combined_labels = np.concatenate(all_labels, axis=0)
        else:
            combined_bboxes = np.zeros((0, 4))
            combined_labels = np.zeros((0,))
        
        return mosaic, combined_bboxes, combined_labels

