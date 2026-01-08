"""
YOLO Object Detection Model

Implements YOLOv8 for real-time object detection with support for
various model sizes and deployment optimizations.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from loguru import logger

try:
    from ultralytics import YOLO
    ULTRALYTICS_AVAILABLE = True
except ImportError:
    ULTRALYTICS_AVAILABLE = False
    logger.warning("Ultralytics not available. Install with: pip install ultralytics")

from ..base import DetectionModel


class YOLODetector(DetectionModel):
    """
    YOLOv8 Object Detector
    
    Supports multiple model sizes (n, s, m, l, x) and tasks
    (detection, segmentation, pose, classification).
    
    Example:
        >>> detector = YOLODetector(
        ...     model_size="n",
        ...     num_classes=80,
        ...     conf_threshold=0.25
        ... )
        >>> results = detector.predict(image)
    """
    
    MODEL_SIZES = ["n", "s", "m", "l", "x"]
    
    def __init__(
        self,
        model_size: str = "n",
        num_classes: int = 80,
        weights_path: Optional[str] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        input_size: Tuple[int, int] = (640, 640),
        device: Optional[str] = None,
        half_precision: bool = False,
    ):
        """
        Initialize YOLO detector.
        
        Args:
            model_size: Model size variant (n, s, m, l, x)
            num_classes: Number of detection classes
            weights_path: Path to custom weights file
            conf_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            input_size: Input image size (height, width)
            device: Device to run inference on
            half_precision: Use FP16 inference
        """
        if not ULTRALYTICS_AVAILABLE:
            raise ImportError("Ultralytics is required. Install with: pip install ultralytics")
        
        if model_size not in self.MODEL_SIZES:
            raise ValueError(f"Invalid model_size. Choose from: {self.MODEL_SIZES}")
        
        super().__init__(
            name=f"YOLOv8{model_size}",
            num_classes=num_classes,
            conf_threshold=conf_threshold,
            iou_threshold=iou_threshold,
            device=device,
        )
        
        self.model_size = model_size
        self.input_size = input_size
        self.half_precision = half_precision
        
        # Initialize model
        if weights_path:
            self.model = YOLO(weights_path)
        else:
            self.model = YOLO(f"yolov8{model_size}.pt")
        
        # Move to device and set precision
        self.model.to(self.device)
        if half_precision and self.device.type == "cuda":
            self.model.model.half()
        
        logger.info(f"YOLOv8{model_size} initialized on {self.device}")
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass for detection.
        
        Args:
            x: Input tensor of shape (N, 3, H, W)
            
        Returns:
            Tuple of (boxes, scores, labels) tensors
        """
        results = self.model(x, verbose=False)
        
        all_boxes = []
        all_scores = []
        all_labels = []
        
        for result in results:
            boxes = result.boxes.xyxy
            scores = result.boxes.conf
            labels = result.boxes.cls
            
            all_boxes.append(boxes)
            all_scores.append(scores)
            all_labels.append(labels)
        
        return (
            torch.cat(all_boxes) if all_boxes else torch.empty(0, 4),
            torch.cat(all_scores) if all_scores else torch.empty(0),
            torch.cat(all_labels) if all_labels else torch.empty(0),
        )
    
    def preprocess(self, image: np.ndarray) -> torch.Tensor:
        """
        Preprocess image for YOLO inference.
        
        Args:
            image: Input image (H, W, C) in BGR format
            
        Returns:
            Preprocessed tensor (1, 3, H, W)
        """
        # Resize maintaining aspect ratio
        h, w = image.shape[:2]
        target_h, target_w = self.input_size
        
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Pad to target size
        pad_w = (target_w - new_w) // 2
        pad_h = (target_h - new_h) // 2
        
        padded = cv2.copyMakeBorder(
            resized,
            pad_h, target_h - new_h - pad_h,
            pad_w, target_w - new_w - pad_w,
            cv2.BORDER_CONSTANT,
            value=(114, 114, 114)
        )
        
        # Convert to tensor
        tensor = torch.from_numpy(padded).permute(2, 0, 1).float()
        tensor = tensor / 255.0
        tensor = tensor.unsqueeze(0)
        
        if self.half_precision and self.device.type == "cuda":
            tensor = tensor.half()
        
        return tensor
    
    def postprocess(
        self,
        output: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> List[Dict[str, Any]]:
        """
        Postprocess YOLO output to detection results.
        
        Args:
            output: Tuple of (boxes, scores, labels)
            
        Returns:
            List of detection dictionaries
        """
        boxes, scores, labels = output
        
        detections = []
        for i in range(len(boxes)):
            if scores[i] >= self.conf_threshold:
                box = boxes[i].cpu().numpy()
                detections.append({
                    "bbox": box.tolist(),
                    "score": float(scores[i].cpu()),
                    "class_id": int(labels[i].cpu()),
                    "class_name": self.get_class_name(int(labels[i].cpu())),
                })
        
        return detections
    
    def predict(
        self,
        image: Union[np.ndarray, str, Path],
        augment: bool = False,
        visualize: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Run detection on image.
        
        Args:
            image: Input image (array or path)
            augment: Apply test-time augmentation
            visualize: Visualize detections
            
        Returns:
            List of detection results
        """
        results = self.model(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            augment=augment,
            verbose=False,
        )
        
        detections = []
        for result in results:
            for box in result.boxes:
                detections.append({
                    "bbox": box.xyxy[0].cpu().numpy().tolist(),
                    "score": float(box.conf.cpu()),
                    "class_id": int(box.cls.cpu()),
                    "class_name": result.names[int(box.cls.cpu())],
                })
        
        return detections
    
    def predict_batch(
        self,
        images: List[np.ndarray],
        batch_size: int = 8,
    ) -> List[List[Dict[str, Any]]]:
        """
        Run detection on batch of images.
        
        Args:
            images: List of input images
            batch_size: Batch size for inference
            
        Returns:
            List of detection results for each image
        """
        all_detections = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            results = self.model(
                batch,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False,
            )
            
            for result in results:
                detections = []
                for box in result.boxes:
                    detections.append({
                        "bbox": box.xyxy[0].cpu().numpy().tolist(),
                        "score": float(box.conf.cpu()),
                        "class_id": int(box.cls.cpu()),
                        "class_name": result.names[int(box.cls.cpu())],
                    })
                all_detections.append(detections)
        
        return all_detections
    
    def get_class_name(self, class_id: int) -> str:
        """Get class name from class ID."""
        if hasattr(self.model, "names"):
            return self.model.names.get(class_id, f"class_{class_id}")
        return f"class_{class_id}"
    
    def export_onnx(
        self,
        output_path: Union[str, Path],
        input_size: Optional[Tuple[int, int]] = None,
        opset_version: int = 12,
        simplify: bool = True,
        dynamic: bool = False,
        half: bool = False,
    ) -> Path:
        """
        Export model to ONNX format.
        
        Args:
            output_path: Output ONNX file path
            input_size: Input size for export
            opset_version: ONNX opset version
            simplify: Simplify ONNX model
            dynamic: Use dynamic input shapes
            half: Export as FP16
            
        Returns:
            Path to exported ONNX model
        """
        input_size = input_size or self.input_size
        
        export_path = self.model.export(
            format="onnx",
            imgsz=input_size,
            opset=opset_version,
            simplify=simplify,
            dynamic=dynamic,
            half=half,
        )
        
        logger.info(f"Model exported to {export_path}")
        return Path(export_path)
    
    def export_tensorrt(
        self,
        output_path: Union[str, Path],
        input_size: Optional[Tuple[int, int]] = None,
        half: bool = True,
        int8: bool = False,
        workspace: int = 4,
    ) -> Path:
        """
        Export model to TensorRT format.
        
        Args:
            output_path: Output TensorRT engine path
            input_size: Input size for export
            half: Use FP16 precision
            int8: Use INT8 quantization
            workspace: GPU workspace size in GB
            
        Returns:
            Path to exported TensorRT engine
        """
        input_size = input_size or self.input_size
        
        export_path = self.model.export(
            format="engine",
            imgsz=input_size,
            half=half,
            int8=int8,
            workspace=workspace,
        )
        
        logger.info(f"TensorRT engine exported to {export_path}")
        return Path(export_path)
    
    def benchmark(
        self,
        input_size: Optional[Tuple[int, int]] = None,
        warmup_iterations: int = 10,
        test_iterations: int = 100,
    ) -> Dict[str, float]:
        """
        Benchmark model inference speed.
        
        Args:
            input_size: Input size for benchmark
            warmup_iterations: Number of warmup iterations
            test_iterations: Number of test iterations
            
        Returns:
            Dictionary with benchmark results
        """
        import time
        
        input_size = input_size or self.input_size
        dummy_input = np.random.randint(0, 255, (*input_size, 3), dtype=np.uint8)
        
        # Warmup
        for _ in range(warmup_iterations):
            _ = self.predict(dummy_input)
        
        # Synchronize CUDA
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        
        # Benchmark
        start_time = time.perf_counter()
        for _ in range(test_iterations):
            _ = self.predict(dummy_input)
        
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        
        total_time = time.perf_counter() - start_time
        avg_time = total_time / test_iterations
        fps = 1.0 / avg_time
        
        results = {
            "avg_latency_ms": avg_time * 1000,
            "fps": fps,
            "total_time_s": total_time,
            "iterations": test_iterations,
            "input_size": input_size,
            "device": str(self.device),
        }
        
        logger.info(f"Benchmark: {fps:.1f} FPS, {avg_time*1000:.2f}ms latency")
        return results

