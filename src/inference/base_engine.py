"""
Base Inference Engine

Abstract base class for all inference engines.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
from loguru import logger


class BaseEngine(ABC):
    """
    Abstract base class for inference engines.
    
    Provides a unified interface for running inference across
    different runtime backends.
    """
    
    def __init__(
        self,
        model_path: Union[str, Path],
        device: str = "cuda:0",
        precision: str = "fp32",
    ):
        """
        Initialize inference engine.
        
        Args:
            model_path: Path to model file
            device: Device to run inference on
            precision: Inference precision (fp32, fp16, int8)
        """
        self.model_path = Path(model_path)
        self.device = device
        self.precision = precision
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        self._input_shapes: Dict[str, Tuple[int, ...]] = {}
        self._output_shapes: Dict[str, Tuple[int, ...]] = {}
        self._input_dtypes: Dict[str, np.dtype] = {}
        self._output_dtypes: Dict[str, np.dtype] = {}
    
    @abstractmethod
    def load_model(self) -> None:
        """Load model and prepare for inference."""
        pass
    
    @abstractmethod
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
        pass
    
    @abstractmethod
    def warmup(self, iterations: int = 10) -> None:
        """
        Warm up the engine with dummy inputs.
        
        Args:
            iterations: Number of warmup iterations
        """
        pass
    
    def get_input_shapes(self) -> Dict[str, Tuple[int, ...]]:
        """Get expected input shapes."""
        return self._input_shapes
    
    def get_output_shapes(self) -> Dict[str, Tuple[int, ...]]:
        """Get expected output shapes."""
        return self._output_shapes
    
    def get_input_dtypes(self) -> Dict[str, np.dtype]:
        """Get expected input data types."""
        return self._input_dtypes
    
    def get_output_dtypes(self) -> Dict[str, np.dtype]:
        """Get expected output data types."""
        return self._output_dtypes
    
    def benchmark(
        self,
        warmup_iterations: int = 10,
        test_iterations: int = 100,
    ) -> Dict[str, float]:
        """
        Benchmark inference performance.
        
        Args:
            warmup_iterations: Number of warmup iterations
            test_iterations: Number of test iterations
            
        Returns:
            Dictionary with benchmark results
        """
        import time
        
        # Create dummy inputs
        dummy_inputs = {}
        for name, shape in self._input_shapes.items():
            dtype = self._input_dtypes.get(name, np.float32)
            dummy_inputs[name] = np.random.rand(*shape).astype(dtype)
        
        # Warmup
        self.warmup(warmup_iterations)
        
        # Benchmark
        start_time = time.perf_counter()
        for _ in range(test_iterations):
            _ = self.infer(dummy_inputs)
        total_time = time.perf_counter() - start_time
        
        avg_time = total_time / test_iterations
        fps = 1.0 / avg_time
        
        results = {
            "avg_latency_ms": avg_time * 1000,
            "fps": fps,
            "total_time_s": total_time,
            "iterations": test_iterations,
            "device": self.device,
            "precision": self.precision,
        }
        
        logger.info(f"Benchmark: {fps:.1f} FPS, {avg_time*1000:.2f}ms latency")
        return results

