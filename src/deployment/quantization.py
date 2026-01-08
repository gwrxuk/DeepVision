"""
Model Quantization

Utilities for quantizing models to lower precision for
faster inference and reduced memory usage.
"""

from typing import Any, Callable, Dict, Generator, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
from loguru import logger

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class Quantizer:
    """
    Model Quantizer
    
    Quantize PyTorch models using various techniques:
    - Dynamic quantization
    - Static quantization (PTQ)
    - Quantization-aware training (QAT)
    
    Example:
        >>> quantizer = Quantizer()
        >>> quantized_model = quantizer.dynamic_quantize(model)
    """
    
    def __init__(self, device: str = "cpu"):
        """
        Initialize quantizer.
        
        Args:
            device: Device for quantization (usually CPU)
        """
        self.device = device
    
    def dynamic_quantize(
        self,
        model: nn.Module,
        dtype: torch.dtype = torch.qint8,
        modules_to_quantize: Optional[List[type]] = None,
    ) -> nn.Module:
        """
        Apply dynamic quantization to model.
        
        Weights are quantized ahead of time, activations are
        quantized dynamically at runtime.
        
        Args:
            model: Model to quantize
            dtype: Quantization dtype (qint8 or float16)
            modules_to_quantize: Module types to quantize
            
        Returns:
            Quantized model
        """
        logger.info("Applying dynamic quantization...")
        
        if modules_to_quantize is None:
            modules_to_quantize = [nn.Linear, nn.LSTM, nn.GRU, nn.LSTMCell, nn.GRUCell]
        
        model = model.to("cpu")
        model.eval()
        
        quantized_model = torch.quantization.quantize_dynamic(
            model,
            modules_to_quantize,
            dtype=dtype,
        )
        
        # Compare model sizes
        original_size = self._get_model_size(model)
        quantized_size = self._get_model_size(quantized_model)
        
        logger.info(f"Model size: {original_size:.2f}MB -> {quantized_size:.2f}MB "
                   f"({(1 - quantized_size/original_size)*100:.1f}% reduction)")
        
        return quantized_model
    
    def static_quantize(
        self,
        model: nn.Module,
        calibration_loader: DataLoader,
        num_calibration_batches: int = 100,
    ) -> nn.Module:
        """
        Apply static (post-training) quantization.
        
        Both weights and activations are quantized using
        calibration data to determine optimal scaling factors.
        
        Args:
            model: Model to quantize
            calibration_loader: DataLoader for calibration
            num_calibration_batches: Number of batches for calibration
            
        Returns:
            Quantized model
        """
        logger.info("Applying static quantization...")
        
        model = model.to("cpu")
        model.eval()
        
        # Fuse modules
        model = self._fuse_modules(model)
        
        # Set quantization config
        model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
        
        # Prepare for calibration
        prepared_model = torch.quantization.prepare(model)
        
        # Run calibration
        logger.info(f"Running calibration with {num_calibration_batches} batches...")
        with torch.no_grad():
            for i, (inputs, _) in enumerate(calibration_loader):
                if i >= num_calibration_batches:
                    break
                inputs = inputs.to("cpu")
                prepared_model(inputs)
        
        # Convert to quantized model
        quantized_model = torch.quantization.convert(prepared_model)
        
        # Compare sizes
        original_size = self._get_model_size(model)
        quantized_size = self._get_model_size(quantized_model)
        
        logger.info(f"Model size: {original_size:.2f}MB -> {quantized_size:.2f}MB "
                   f"({(1 - quantized_size/original_size)*100:.1f}% reduction)")
        
        return quantized_model
    
    def prepare_qat(
        self,
        model: nn.Module,
        backend: str = "fbgemm",
    ) -> nn.Module:
        """
        Prepare model for quantization-aware training.
        
        Args:
            model: Model to prepare
            backend: Quantization backend (fbgemm for x86, qnnpack for ARM)
            
        Returns:
            Model prepared for QAT
        """
        logger.info("Preparing model for quantization-aware training...")
        
        model = model.to("cpu")
        model.train()
        
        # Fuse modules
        model = self._fuse_modules(model)
        
        # Set QAT config
        model.qconfig = torch.quantization.get_default_qat_qconfig(backend)
        
        # Prepare for QAT
        prepared_model = torch.quantization.prepare_qat(model)
        
        logger.info("Model prepared for QAT. Train normally, then call convert_qat().")
        
        return prepared_model
    
    def convert_qat(self, model: nn.Module) -> nn.Module:
        """
        Convert QAT model to quantized model after training.
        
        Args:
            model: QAT-trained model
            
        Returns:
            Quantized model
        """
        logger.info("Converting QAT model to quantized model...")
        
        model = model.to("cpu")
        model.eval()
        
        quantized_model = torch.quantization.convert(model)
        
        return quantized_model
    
    def _fuse_modules(self, model: nn.Module) -> nn.Module:
        """
        Fuse compatible modules for better quantization.
        
        Fuses patterns like Conv-BN-ReLU into single operations.
        """
        # Common fusion patterns
        patterns = [
            ['conv', 'bn', 'relu'],
            ['conv', 'bn'],
            ['conv', 'relu'],
            ['linear', 'relu'],
        ]
        
        # Try to fuse if model supports it
        if hasattr(model, 'fuse_model'):
            model.fuse_model()
        
        return model
    
    def _get_model_size(self, model: nn.Module) -> float:
        """Get model size in MB."""
        torch.save(model.state_dict(), "/tmp/temp_model.pt")
        size = Path("/tmp/temp_model.pt").stat().st_size / (1024 * 1024)
        Path("/tmp/temp_model.pt").unlink()
        return size
    
    def benchmark_quantized(
        self,
        original_model: nn.Module,
        quantized_model: nn.Module,
        input_shape: Tuple[int, ...],
        iterations: int = 100,
    ) -> Dict[str, float]:
        """
        Benchmark original vs quantized model.
        
        Args:
            original_model: Original model
            quantized_model: Quantized model
            input_shape: Input tensor shape
            iterations: Number of iterations
            
        Returns:
            Dictionary with benchmark results
        """
        import time
        
        dummy_input = torch.randn(*input_shape)
        
        # Benchmark original
        original_model.eval()
        with torch.no_grad():
            # Warmup
            for _ in range(10):
                _ = original_model(dummy_input)
            
            start = time.perf_counter()
            for _ in range(iterations):
                _ = original_model(dummy_input)
            original_time = time.perf_counter() - start
        
        # Benchmark quantized
        quantized_model.eval()
        with torch.no_grad():
            # Warmup
            for _ in range(10):
                _ = quantized_model(dummy_input)
            
            start = time.perf_counter()
            for _ in range(iterations):
                _ = quantized_model(dummy_input)
            quantized_time = time.perf_counter() - start
        
        results = {
            "original_time_ms": (original_time / iterations) * 1000,
            "quantized_time_ms": (quantized_time / iterations) * 1000,
            "speedup": original_time / quantized_time,
            "original_size_mb": self._get_model_size(original_model),
            "quantized_size_mb": self._get_model_size(quantized_model),
        }
        
        logger.info(f"Original: {results['original_time_ms']:.2f}ms, "
                   f"Quantized: {results['quantized_time_ms']:.2f}ms, "
                   f"Speedup: {results['speedup']:.2f}x")
        
        return results


class INT8Calibrator:
    """
    INT8 Calibrator for TensorRT
    
    Provides calibration data for INT8 quantization.
    """
    
    def __init__(
        self,
        data_loader: DataLoader,
        cache_file: str = "calibration.cache",
        num_batches: int = 100,
    ):
        """
        Initialize calibrator.
        
        Args:
            data_loader: DataLoader providing calibration data
            cache_file: Path to cache calibration data
            num_batches: Number of batches for calibration
        """
        self.data_loader = data_loader
        self.cache_file = cache_file
        self.num_batches = num_batches
        self.batch_iter = iter(data_loader)
        self.current_batch = 0
    
    def get_batch(self, names: List[str]) -> Optional[List[np.ndarray]]:
        """Get next calibration batch."""
        if self.current_batch >= self.num_batches:
            return None
        
        try:
            batch = next(self.batch_iter)
            if isinstance(batch, (tuple, list)):
                batch = batch[0]
            
            batch = batch.numpy().astype(np.float32)
            self.current_batch += 1
            
            return [batch]
        except StopIteration:
            return None
    
    def read_calibration_cache(self) -> Optional[bytes]:
        """Read cached calibration data."""
        if Path(self.cache_file).exists():
            with open(self.cache_file, 'rb') as f:
                return f.read()
        return None
    
    def write_calibration_cache(self, cache: bytes) -> None:
        """Write calibration data to cache."""
        with open(self.cache_file, 'wb') as f:
            f.write(cache)

