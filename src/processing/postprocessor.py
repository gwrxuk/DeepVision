"""
Output Postprocessing

Standard postprocessing for detection, segmentation, and classification outputs.
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from loguru import logger


class Postprocessor:
    """
    Output Postprocessor
    
    Handles common postprocessing operations for model outputs.
    
    Example:
        >>> postprocessor = Postprocessor(
        ...     conf_threshold=0.25,
        ...     iou_threshold=0.45
        ... )
        >>> detections = postprocessor.process_detections(outputs, metadata)
    """
    
    def __init__(
        self,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_detections: int = 100,
        class_names: Optional[List[str]] = None,
    ):
        """
        Initialize postprocessor.
        
        Args:
            conf_threshold: Confidence threshold for filtering
            iou_threshold: IoU threshold for NMS
            max_detections: Maximum number of detections
            class_names: List of class names
        """
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.max_detections = max_detections
        self.class_names = class_names or []
    
    def process_detections(
        self,
        outputs: np.ndarray,
        metadata: Dict,
    ) -> List[Dict[str, Any]]:
        """
        Process detection model outputs.
        
        Args:
            outputs: Model outputs (various formats supported)
            metadata: Preprocessing metadata
            
        Returns:
            List of detection dictionaries
        """
        # Handle different output formats
        if outputs.ndim == 3:
            # Format: [batch, num_predictions, 4+1+num_classes] or [batch, 4+1+num_classes, num_predictions]
            outputs = outputs[0]  # Remove batch dimension
            
            if outputs.shape[0] < outputs.shape[1]:
                # Transpose if needed
                outputs = outputs.T
        
        # Extract boxes, scores, and classes
        if outputs.shape[1] == 6:
            # Format: [x1, y1, x2, y2, score, class]
            boxes = outputs[:, :4]
            scores = outputs[:, 4]
            class_ids = outputs[:, 5].astype(int)
        else:
            # Format: [x, y, w, h, obj_conf, cls1, cls2, ...]
            boxes = self._xywh_to_xyxy(outputs[:, :4])
            obj_conf = outputs[:, 4]
            class_probs = outputs[:, 5:]
            
            class_ids = np.argmax(class_probs, axis=1)
            class_conf = class_probs[np.arange(len(class_probs)), class_ids]
            scores = obj_conf * class_conf
        
        # Filter by confidence
        mask = scores >= self.conf_threshold
        boxes = boxes[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]
        
        # Apply NMS
        if len(boxes) > 0:
            indices = self._nms(boxes, scores, self.iou_threshold)
            boxes = boxes[indices]
            scores = scores[indices]
            class_ids = class_ids[indices]
        
        # Limit detections
        if len(boxes) > self.max_detections:
            top_indices = np.argsort(scores)[-self.max_detections:]
            boxes = boxes[top_indices]
            scores = scores[top_indices]
            class_ids = class_ids[top_indices]
        
        # Scale boxes back to original image size
        boxes = self._scale_boxes(boxes, metadata)
        
        # Build results
        detections = []
        for i in range(len(boxes)):
            det = {
                "bbox": boxes[i].tolist(),
                "score": float(scores[i]),
                "class_id": int(class_ids[i]),
                "class_name": self._get_class_name(int(class_ids[i])),
            }
            detections.append(det)
        
        return detections
    
    def process_segmentation(
        self,
        outputs: np.ndarray,
        metadata: Dict,
        threshold: float = 0.5,
    ) -> np.ndarray:
        """
        Process segmentation model outputs.
        
        Args:
            outputs: Segmentation logits or probabilities
            metadata: Preprocessing metadata
            threshold: Threshold for binary segmentation
            
        Returns:
            Segmentation mask at original resolution
        """
        # Remove batch dimension if present
        if outputs.ndim == 4:
            outputs = outputs[0]
        
        # Get class predictions
        if outputs.shape[0] == 1:
            # Binary segmentation
            mask = (outputs[0] > threshold).astype(np.uint8)
        else:
            # Multi-class segmentation
            mask = np.argmax(outputs, axis=0).astype(np.uint8)
        
        # Resize to original size
        original_shape = metadata["original_shape"]
        mask = cv2.resize(
            mask,
            (original_shape[1], original_shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        
        return mask
    
    def process_classification(
        self,
        outputs: np.ndarray,
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Process classification model outputs.
        
        Args:
            outputs: Classification logits
            top_k: Number of top predictions to return
            
        Returns:
            List of top-k predictions
        """
        # Remove batch dimension
        if outputs.ndim == 2:
            outputs = outputs[0]
        
        # Apply softmax
        probs = self._softmax(outputs)
        
        # Get top-k
        top_indices = np.argsort(probs)[-top_k:][::-1]
        
        predictions = []
        for idx in top_indices:
            predictions.append({
                "class_id": int(idx),
                "class_name": self._get_class_name(int(idx)),
                "probability": float(probs[idx]),
            })
        
        return predictions
    
    def _xywh_to_xyxy(self, boxes: np.ndarray) -> np.ndarray:
        """Convert xywh boxes to xyxy format."""
        xyxy = np.zeros_like(boxes)
        xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # x1
        xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # y1
        xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2  # x2
        xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2  # y2
        return xyxy
    
    def _nms(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        iou_threshold: float,
    ) -> np.ndarray:
        """Apply Non-Maximum Suppression."""
        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]
        
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            intersection = w * h
            
            iou = intersection / (areas[i] + areas[order[1:]] - intersection)
            
            indices = np.where(iou <= iou_threshold)[0]
            order = order[indices + 1]
        
        return np.array(keep)
    
    def _scale_boxes(
        self,
        boxes: np.ndarray,
        metadata: Dict,
    ) -> np.ndarray:
        """Scale boxes back to original image size."""
        scale = metadata["scale"]
        padding = metadata["padding"]
        
        # Remove padding offset
        boxes[:, [0, 2]] -= padding[0]
        boxes[:, [1, 3]] -= padding[1]
        
        # Scale to original size
        boxes[:, [0, 2]] /= scale[0]
        boxes[:, [1, 3]] /= scale[1]
        
        # Clip to original image bounds
        original_shape = metadata["original_shape"]
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, original_shape[1])
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, original_shape[0])
        
        return boxes
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()
    
    def _get_class_name(self, class_id: int) -> str:
        """Get class name from ID."""
        if class_id < len(self.class_names):
            return self.class_names[class_id]
        return f"class_{class_id}"
    
    def set_class_names(self, class_names: List[str]) -> None:
        """Set class names."""
        self.class_names = class_names


class Visualizer:
    """
    Visualization utilities for detection and segmentation results.
    """
    
    # Color palette for visualization
    COLORS = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
        (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
        (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
    ]
    
    @classmethod
    def draw_detections(
        cls,
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        line_thickness: int = 2,
        font_scale: float = 0.5,
    ) -> np.ndarray:
        """
        Draw detection results on image.
        
        Args:
            image: Input image
            detections: List of detection dictionaries
            line_thickness: Bounding box line thickness
            font_scale: Label font scale
            
        Returns:
            Image with drawn detections
        """
        result = image.copy()
        
        for det in detections:
            bbox = [int(x) for x in det["bbox"]]
            class_id = det["class_id"]
            score = det["score"]
            class_name = det.get("class_name", f"class_{class_id}")
            
            color = cls.COLORS[class_id % len(cls.COLORS)]
            
            # Draw box
            cv2.rectangle(
                result,
                (bbox[0], bbox[1]),
                (bbox[2], bbox[3]),
                color,
                line_thickness,
            )
            
            # Draw label
            label = f"{class_name}: {score:.2f}"
            (label_w, label_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
            )
            
            cv2.rectangle(
                result,
                (bbox[0], bbox[1] - label_h - baseline - 5),
                (bbox[0] + label_w, bbox[1]),
                color,
                -1,
            )
            
            cv2.putText(
                result,
                label,
                (bbox[0], bbox[1] - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (255, 255, 255),
                1,
            )
        
        return result
    
    @classmethod
    def draw_segmentation(
        cls,
        image: np.ndarray,
        mask: np.ndarray,
        alpha: float = 0.5,
    ) -> np.ndarray:
        """
        Draw segmentation mask overlay on image.
        
        Args:
            image: Input image
            mask: Segmentation mask
            alpha: Overlay transparency
            
        Returns:
            Image with segmentation overlay
        """
        result = image.copy()
        
        # Create colored mask
        colored_mask = np.zeros_like(image)
        unique_classes = np.unique(mask)
        
        for class_id in unique_classes:
            if class_id == 0:  # Skip background
                continue
            color = cls.COLORS[class_id % len(cls.COLORS)]
            colored_mask[mask == class_id] = color
        
        # Blend
        result = cv2.addWeighted(result, 1 - alpha, colored_mask, alpha, 0)
        
        return result

