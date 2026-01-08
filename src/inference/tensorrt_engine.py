"""
TensorRT Inference Engine

High-performance inference using NVIDIA TensorRT for maximum GPU efficiency.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
from loguru import logger

# TensorRT imports (optional)
try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False
    logger.warning("TensorRT not available. Install TensorRT and pycuda for GPU optimization.")

from .base_engine import BaseEngine


class TensorRTEngine(BaseEngine):
    """
    TensorRT Inference Engine
    
    High-performance GPU inference using NVIDIA TensorRT.
    Supports FP32, FP16, and INT8 precision.
    
    Example:
        >>> engine = TensorRTEngine(
        ...     model_path="model.engine",
        ...     device="cuda:0",
        ...     precision="fp16"
        ... )
        >>> engine.load_model()
        >>> outputs = engine.infer({"input": image_array})
    """
    
    def __init__(
        self,
        model_path: Union[str, Path],
        device: str = "cuda:0",
        precision: str = "fp16",
        max_batch_size: int = 1,
        workspace_size: int = 4,  # GB
    ):
        """
        Initialize TensorRT engine.
        
        Args:
            model_path: Path to TensorRT engine file (.engine, .plan) or ONNX file
            device: CUDA device to run inference on
            precision: Inference precision (fp32, fp16, int8)
            max_batch_size: Maximum batch size for dynamic batching
            workspace_size: GPU workspace size in GB
        """
        if not TRT_AVAILABLE:
            raise ImportError("TensorRT is required. Install tensorrt and pycuda packages.")
        
        super().__init__(model_path, device, precision)
        
        self.max_batch_size = max_batch_size
        self.workspace_size = workspace_size * (1 << 30)  # Convert to bytes
        
        self.engine = None
        self.context = None
        self.stream = None
        self.bindings = []
        self.host_inputs = {}
        self.host_outputs = {}
        self.device_inputs = {}
        self.device_outputs = {}
    
    def load_model(self) -> None:
        """Load TensorRT engine."""
        logger.info(f"Loading TensorRT engine from {self.model_path}")
        
        # Create CUDA stream
        self.stream = cuda.Stream()
        
        # Check file extension
        if self.model_path.suffix in ['.onnx']:
            # Build engine from ONNX
            self._build_engine_from_onnx()
        else:
            # Load pre-built engine
            self._load_engine()
        
        # Create execution context
        self.context = self.engine.create_execution_context()
        
        # Allocate buffers
        self._allocate_buffers()
        
        logger.info("TensorRT engine loaded successfully")
    
    def _load_engine(self) -> None:
        """Load pre-built TensorRT engine."""
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        
        with open(self.model_path, 'rb') as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        if self.engine is None:
            raise RuntimeError("Failed to load TensorRT engine")
    
    def _build_engine_from_onnx(self) -> None:
        """Build TensorRT engine from ONNX model."""
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, TRT_LOGGER)
        
        # Parse ONNX model
        with open(self.model_path, 'rb') as f:
            if not parser.parse(f.read()):
                for i in range(parser.num_errors):
                    logger.error(f"ONNX parse error: {parser.get_error(i)}")
                raise RuntimeError("Failed to parse ONNX model")
        
        # Configure builder
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, self.workspace_size)
        
        # Set precision
        if self.precision == "fp16" and builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
            logger.info("Enabled FP16 precision")
        elif self.precision == "int8" and builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)
            logger.info("Enabled INT8 precision")
        
        # Build engine
        logger.info("Building TensorRT engine (this may take a while)...")
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            raise RuntimeError("Failed to build TensorRT engine")
        
        runtime = trt.Runtime(TRT_LOGGER)
        self.engine = runtime.deserialize_cuda_engine(serialized_engine)
        
        # Save engine for future use
        engine_path = self.model_path.with_suffix('.engine')
        with open(engine_path, 'wb') as f:
            f.write(serialized_engine)
        logger.info(f"Engine saved to {engine_path}")
    
    def _allocate_buffers(self) -> None:
        """Allocate host and device buffers."""
        self.bindings = []
        
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            shape = self.engine.get_tensor_shape(name)
            
            # Handle dynamic dimensions
            shape = tuple(s if s > 0 else self.max_batch_size for s in shape)
            size = int(np.prod(shape))
            
            # Allocate host memory
            host_mem = cuda.pagelocked_empty(size, dtype)
            
            # Allocate device memory
            device_mem = cuda.mem_alloc(host_mem.nbytes)
            
            # Store bindings
            self.bindings.append(int(device_mem))
            
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.host_inputs[name] = host_mem
                self.device_inputs[name] = device_mem
                self._input_shapes[name] = shape
                self._input_dtypes[name] = dtype
            else:
                self.host_outputs[name] = host_mem
                self.device_outputs[name] = device_mem
                self._output_shapes[name] = shape
                self._output_dtypes[name] = dtype
        
        logger.info(f"Allocated buffers for {len(self._input_shapes)} inputs, "
                   f"{len(self._output_shapes)} outputs")
    
    def infer(
        self,
        inputs: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """
        Run inference on input data.
        
        Args:
            inputs: Dictionary of input arrays
            
        Returns:
            Dictionary of output arrays
        """
        if self.engine is None:
            raise RuntimeError("Engine not loaded. Call load_model() first.")
        
        # Copy inputs to host memory and transfer to device
        for name, arr in inputs.items():
            if name in self.host_inputs:
                np.copyto(self.host_inputs[name], arr.ravel())
                cuda.memcpy_htod_async(
                    self.device_inputs[name],
                    self.host_inputs[name],
                    self.stream
                )
                
                # Set input shape for dynamic dimensions
                self.context.set_input_shape(name, arr.shape)
        
        # Set tensor addresses
        for name in self.host_inputs:
            self.context.set_tensor_address(name, int(self.device_inputs[name]))
        for name in self.host_outputs:
            self.context.set_tensor_address(name, int(self.device_outputs[name]))
        
        # Execute inference
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        
        # Transfer outputs from device to host
        for name in self.host_outputs:
            cuda.memcpy_dtoh_async(
                self.host_outputs[name],
                self.device_outputs[name],
                self.stream
            )
        
        # Synchronize stream
        self.stream.synchronize()
        
        # Build output dictionary
        outputs = {}
        for name in self.host_outputs:
            shape = self._output_shapes[name]
            outputs[name] = self.host_outputs[name].reshape(shape).copy()
        
        return outputs
    
    def warmup(self, iterations: int = 10) -> None:
        """Warm up the engine with dummy inputs."""
        if self.engine is None:
            raise RuntimeError("Engine not loaded. Call load_model() first.")
        
        logger.info(f"Warming up TensorRT engine with {iterations} iterations")
        
        # Create dummy inputs
        dummy_inputs = {}
        for name, shape in self._input_shapes.items():
            dtype = self._input_dtypes.get(name, np.float32)
            dummy_inputs[name] = np.random.rand(*shape).astype(dtype)
        
        for _ in range(iterations):
            _ = self.infer(dummy_inputs)
        
        logger.info("Warmup complete")
    
    def __del__(self):
        """Cleanup resources."""
        # Free device memory
        for mem in list(self.device_inputs.values()) + list(self.device_outputs.values()):
            if mem is not None:
                try:
                    mem.free()
                except:
                    pass

