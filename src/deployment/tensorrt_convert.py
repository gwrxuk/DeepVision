"""
TensorRT Model Conversion

Utilities for converting ONNX models to TensorRT engines.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
from loguru import logger

try:
    import tensorrt as trt
    TRT_AVAILABLE = True
except ImportError:
    TRT_AVAILABLE = False
    logger.warning("TensorRT not available. Install TensorRT for GPU optimization.")


class TensorRTConverter:
    """
    TensorRT Model Converter
    
    Convert ONNX models to optimized TensorRT engines for
    high-performance GPU inference.
    
    Example:
        >>> converter = TensorRTConverter(precision="fp16")
        >>> converter.convert(
        ...     onnx_path="model.onnx",
        ...     engine_path="model.engine",
        ... )
    """
    
    def __init__(
        self,
        precision: str = "fp16",
        workspace_size_gb: int = 4,
        max_batch_size: int = 1,
        calibrator: Optional[Any] = None,
    ):
        """
        Initialize TensorRT converter.
        
        Args:
            precision: Target precision (fp32, fp16, int8)
            workspace_size_gb: GPU workspace size in GB
            max_batch_size: Maximum batch size
            calibrator: INT8 calibrator for quantization
        """
        if not TRT_AVAILABLE:
            raise ImportError("TensorRT is required. Install tensorrt package.")
        
        self.precision = precision
        self.workspace_size = workspace_size_gb * (1 << 30)
        self.max_batch_size = max_batch_size
        self.calibrator = calibrator
        
        self.logger = trt.Logger(trt.Logger.WARNING)
    
    def convert(
        self,
        onnx_path: Union[str, Path],
        engine_path: Union[str, Path],
        input_shapes: Optional[Dict[str, Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]]] = None,
    ) -> Path:
        """
        Convert ONNX model to TensorRT engine.
        
        Args:
            onnx_path: Path to ONNX model
            engine_path: Path for TensorRT engine output
            input_shapes: Dictionary of input names to (min, opt, max) shapes
                         for dynamic input support
            
        Returns:
            Path to TensorRT engine
        """
        onnx_path = Path(onnx_path)
        engine_path = Path(engine_path)
        engine_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Converting ONNX to TensorRT: {onnx_path}")
        logger.info(f"Precision: {self.precision}")
        
        # Create builder
        builder = trt.Builder(self.logger)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, self.logger)
        
        # Parse ONNX model
        with open(onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                errors = []
                for i in range(parser.num_errors):
                    errors.append(str(parser.get_error(i)))
                raise RuntimeError(f"ONNX parsing failed: {errors}")
        
        logger.info(f"Parsed ONNX model with {network.num_layers} layers")
        
        # Configure builder
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, self.workspace_size)
        
        # Set precision flags
        if self.precision == "fp16":
            if builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
                logger.info("Enabled FP16 precision")
            else:
                logger.warning("FP16 not supported on this platform")
        
        elif self.precision == "int8":
            if builder.platform_has_fast_int8:
                config.set_flag(trt.BuilderFlag.INT8)
                if self.calibrator:
                    config.int8_calibrator = self.calibrator
                else:
                    logger.warning("INT8 requires calibrator for best accuracy")
                logger.info("Enabled INT8 precision")
            else:
                logger.warning("INT8 not supported on this platform")
        
        # Configure dynamic shapes if provided
        if input_shapes:
            profile = builder.create_optimization_profile()
            
            for name, (min_shape, opt_shape, max_shape) in input_shapes.items():
                profile.set_shape(name, min_shape, opt_shape, max_shape)
                logger.info(f"Dynamic shape for {name}: min={min_shape}, opt={opt_shape}, max={max_shape}")
            
            config.add_optimization_profile(profile)
        
        # Build engine
        logger.info("Building TensorRT engine (this may take several minutes)...")
        
        serialized_engine = builder.build_serialized_network(network, config)
        
        if serialized_engine is None:
            raise RuntimeError("Failed to build TensorRT engine")
        
        # Save engine
        with open(engine_path, 'wb') as f:
            f.write(serialized_engine)
        
        engine_size = engine_path.stat().st_size / (1024 * 1024)
        logger.info(f"TensorRT engine saved: {engine_path} ({engine_size:.2f} MB)")
        
        return engine_path
    
    def benchmark_engine(
        self,
        engine_path: Union[str, Path],
        input_shapes: Dict[str, Tuple[int, ...]],
        warmup_iterations: int = 10,
        test_iterations: int = 100,
    ) -> Dict[str, float]:
        """
        Benchmark TensorRT engine performance.
        
        Args:
            engine_path: Path to TensorRT engine
            input_shapes: Dictionary of input names to shapes
            warmup_iterations: Number of warmup iterations
            test_iterations: Number of test iterations
            
        Returns:
            Dictionary with benchmark results
        """
        import time
        import pycuda.driver as cuda
        import pycuda.autoinit
        
        engine_path = Path(engine_path)
        
        # Load engine
        with open(engine_path, 'rb') as f:
            runtime = trt.Runtime(self.logger)
            engine = runtime.deserialize_cuda_engine(f.read())
        
        context = engine.create_execution_context()
        stream = cuda.Stream()
        
        # Allocate buffers
        inputs = {}
        outputs = {}
        bindings = []
        
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            dtype = trt.nptype(engine.get_tensor_dtype(name))
            
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                shape = input_shapes.get(name)
                if shape is None:
                    shape = tuple(engine.get_tensor_shape(name))
                
                host_mem = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
                device_mem = cuda.mem_alloc(host_mem.nbytes)
                inputs[name] = (host_mem, device_mem, shape)
                context.set_input_shape(name, shape)
            else:
                shape = tuple(context.get_tensor_shape(name))
                host_mem = cuda.pagelocked_empty(int(np.prod(shape)), dtype)
                device_mem = cuda.mem_alloc(host_mem.nbytes)
                outputs[name] = (host_mem, device_mem, shape)
            
            bindings.append(int(device_mem))
        
        # Set tensor addresses
        for name, (_, device_mem, _) in inputs.items():
            context.set_tensor_address(name, int(device_mem))
        for name, (_, device_mem, _) in outputs.items():
            context.set_tensor_address(name, int(device_mem))
        
        # Warmup
        logger.info(f"Warming up with {warmup_iterations} iterations...")
        for _ in range(warmup_iterations):
            for name, (host_mem, device_mem, _) in inputs.items():
                cuda.memcpy_htod_async(device_mem, host_mem, stream)
            context.execute_async_v3(stream_handle=stream.handle)
            for name, (host_mem, device_mem, _) in outputs.items():
                cuda.memcpy_dtoh_async(host_mem, device_mem, stream)
            stream.synchronize()
        
        # Benchmark
        logger.info(f"Benchmarking with {test_iterations} iterations...")
        start_time = time.perf_counter()
        
        for _ in range(test_iterations):
            for name, (host_mem, device_mem, _) in inputs.items():
                cuda.memcpy_htod_async(device_mem, host_mem, stream)
            context.execute_async_v3(stream_handle=stream.handle)
            for name, (host_mem, device_mem, _) in outputs.items():
                cuda.memcpy_dtoh_async(host_mem, device_mem, stream)
            stream.synchronize()
        
        total_time = time.perf_counter() - start_time
        avg_time = total_time / test_iterations
        fps = 1.0 / avg_time
        
        results = {
            "avg_latency_ms": avg_time * 1000,
            "fps": fps,
            "total_time_s": total_time,
            "iterations": test_iterations,
            "precision": self.precision,
        }
        
        logger.info(f"Benchmark: {fps:.1f} FPS, {avg_time*1000:.2f}ms latency")
        
        # Cleanup
        for _, (_, device_mem, _) in inputs.items():
            device_mem.free()
        for _, (_, device_mem, _) in outputs.items():
            device_mem.free()
        
        return results

