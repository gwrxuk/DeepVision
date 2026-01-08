"""
Jetson Edge Inference

Optimized inference engine for NVIDIA Jetson devices.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path
import time

import numpy as np
from loguru import logger

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False
    logger.warning("TensorRT not available")


class JetsonInference:
    """
    Optimized inference for NVIDIA Jetson devices.
    
    Provides high-performance inference using TensorRT with
    optimizations specific to Jetson hardware.
    
    Example:
        >>> inference = JetsonInference(
        ...     engine_path="model.engine",
        ...     input_size=(640, 640)
        ... )
        >>> results = inference.run(image)
    """
    
    def __init__(
        self,
        engine_path: Union[str, Path],
        input_size: Tuple[int, int] = (640, 640),
        max_batch_size: int = 1,
        num_classes: int = 80,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
    ):
        """
        Initialize Jetson inference engine.
        
        Args:
            engine_path: Path to TensorRT engine
            input_size: Input image size (height, width)
            max_batch_size: Maximum batch size
            num_classes: Number of detection classes
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold for NMS
        """
        if not TRT_AVAILABLE:
            raise ImportError("TensorRT is required for Jetson inference")
        
        self.engine_path = Path(engine_path)
        self.input_size = input_size
        self.max_batch_size = max_batch_size
        self.num_classes = num_classes
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        
        # TensorRT components
        self.engine = None
        self.context = None
        self.stream = None
        
        # Buffers
        self.host_inputs = {}
        self.host_outputs = {}
        self.device_inputs = {}
        self.device_outputs = {}
        
        # Performance tracking
        self.inference_times = []
        
        # Load engine
        self._load_engine()
    
    def _load_engine(self) -> None:
        """Load TensorRT engine and allocate buffers."""
        logger.info(f"Loading TensorRT engine: {self.engine_path}")
        
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        
        # Load engine
        with open(self.engine_path, 'rb') as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        if self.engine is None:
            raise RuntimeError("Failed to load TensorRT engine")
        
        # Create context and stream
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()
        
        # Allocate buffers
        self._allocate_buffers()
        
        # Warmup
        self._warmup()
        
        logger.info("Engine loaded and ready")
    
    def _allocate_buffers(self) -> None:
        """Allocate host and device buffers."""
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            shape = self.engine.get_tensor_shape(name)
            
            # Handle dynamic dimensions
            shape = tuple(s if s > 0 else self.max_batch_size for s in shape)
            size = int(np.prod(shape))
            
            # Allocate memory
            host_mem = cuda.pagelocked_empty(size, dtype)
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.host_inputs[name] = host_mem
                self.device_inputs[name] = device_mem
            else:
                self.host_outputs[name] = host_mem
                self.device_outputs[name] = device_mem
    
    def _warmup(self, iterations: int = 10) -> None:
        """Warm up the engine."""
        logger.info(f"Warming up with {iterations} iterations...")
        
        dummy_input = np.random.rand(
            self.max_batch_size, 3, *self.input_size
        ).astype(np.float32)
        
        for _ in range(iterations):
            self._run_inference(dummy_input)
        
        self.stream.synchronize()
    
    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """
        Preprocess image for inference.
        
        Args:
            image: Input image (H, W, C) in BGR format
            
        Returns:
            Preprocessed array (1, 3, H, W)
        """
        import cv2
        
        h, w = image.shape[:2]
        target_h, target_w = self.input_size
        
        # Letterbox resize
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
        
        # Convert BGR to RGB and normalize
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype(np.float32) / 255.0
        
        # Transpose to CHW and add batch dimension
        tensor = np.transpose(normalized, (2, 0, 1))
        tensor = np.expand_dims(tensor, 0)
        tensor = np.ascontiguousarray(tensor)
        
        return tensor
    
    def _run_inference(self, input_array: np.ndarray) -> np.ndarray:
        """
        Run TensorRT inference.
        
        Args:
            input_array: Preprocessed input array
            
        Returns:
            Raw model output
        """
        # Get input name
        input_name = list(self.host_inputs.keys())[0]
        
        # Copy input to host memory
        np.copyto(self.host_inputs[input_name], input_array.ravel())
        
        # Transfer to device
        cuda.memcpy_htod_async(
            self.device_inputs[input_name],
            self.host_inputs[input_name],
            self.stream
        )
        
        # Set tensor addresses
        for name, device_mem in self.device_inputs.items():
            self.context.set_tensor_address(name, int(device_mem))
        for name, device_mem in self.device_outputs.items():
            self.context.set_tensor_address(name, int(device_mem))
        
        # Execute
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        
        # Transfer output back to host
        output_name = list(self.host_outputs.keys())[0]
        cuda.memcpy_dtoh_async(
            self.host_outputs[output_name],
            self.device_outputs[output_name],
            self.stream
        )
        
        self.stream.synchronize()
        
        return self.host_outputs[output_name].copy()
    
    def postprocess(
        self,
        output: np.ndarray,
        original_shape: Tuple[int, int],
    ) -> List[Dict[str, Any]]:
        """
        Postprocess model output.
        
        Args:
            output: Raw model output
            original_shape: Original image shape (H, W)
            
        Returns:
            List of detection dictionaries
        """
        # Reshape output (assuming YOLO-style output)
        # Adjust based on your specific model output format
        
        detections = []
        
        # Parse detections (simplified example)
        # Actual implementation depends on model output format
        
        return detections
    
    def run(
        self,
        image: np.ndarray,
    ) -> Tuple[List[Dict[str, Any]], float]:
        """
        Run full inference pipeline.
        
        Args:
            image: Input image (H, W, C) in BGR format
            
        Returns:
            Tuple of (detections, inference_time_ms)
        """
        original_shape = image.shape[:2]
        
        # Preprocess
        input_array = self.preprocess(image)
        
        # Run inference
        start_time = time.perf_counter()
        output = self._run_inference(input_array)
        inference_time = (time.perf_counter() - start_time) * 1000
        
        # Track performance
        self.inference_times.append(inference_time)
        if len(self.inference_times) > 100:
            self.inference_times.pop(0)
        
        # Postprocess
        detections = self.postprocess(output, original_shape)
        
        return detections, inference_time
    
    def get_performance_stats(self) -> Dict[str, float]:
        """Get performance statistics."""
        if not self.inference_times:
            return {}
        
        times = np.array(self.inference_times)
        return {
            "avg_latency_ms": float(np.mean(times)),
            "min_latency_ms": float(np.min(times)),
            "max_latency_ms": float(np.max(times)),
            "fps": 1000.0 / float(np.mean(times)),
            "samples": len(times),
        }
    
    def __del__(self):
        """Cleanup resources."""
        for mem in list(self.device_inputs.values()) + list(self.device_outputs.values()):
            try:
                mem.free()
            except:
                pass

