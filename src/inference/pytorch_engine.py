"""
PyTorch Inference Engine

Native PyTorch inference with GPU acceleration.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

from .base_engine import BaseEngine


class PyTorchEngine(BaseEngine):
    """
    PyTorch Inference Engine
    
    Native PyTorch inference with support for GPU acceleration,
    mixed precision, and TorchScript optimization.
    
    Example:
        >>> engine = PyTorchEngine(
        ...     model_path="model.pt",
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
        precision: str = "fp32",
        use_torch_compile: bool = False,
        compile_mode: str = "reduce-overhead",
    ):
        """
        Initialize PyTorch engine.
        
        Args:
            model_path: Path to model file (.pt, .pth)
            device: Device to run inference on
            precision: Inference precision (fp32, fp16)
            use_torch_compile: Use torch.compile for optimization
            compile_mode: torch.compile mode
        """
        super().__init__(model_path, device, precision)
        
        self.use_torch_compile = use_torch_compile
        self.compile_mode = compile_mode
        self.model: Optional[nn.Module] = None
        
        # Set up device
        self._device = torch.device(device)
        
        # Set up precision
        if precision == "fp16":
            self._dtype = torch.float16
        else:
            self._dtype = torch.float32
    
    def load_model(self) -> None:
        """Load PyTorch model."""
        logger.info(f"Loading PyTorch model from {self.model_path}")
        
        # Load model
        checkpoint = torch.load(self.model_path, map_location=self._device)
        
        # Handle different checkpoint formats
        if isinstance(checkpoint, nn.Module):
            self.model = checkpoint
        elif isinstance(checkpoint, dict):
            if "model" in checkpoint:
                self.model = checkpoint["model"]
            else:
                raise ValueError("Checkpoint dict must contain 'model' key")
        else:
            # Try loading as TorchScript
            self.model = torch.jit.load(str(self.model_path), map_location=self._device)
        
        # Move to device and set precision
        self.model = self.model.to(self._device)
        if self._dtype == torch.float16:
            self.model = self.model.half()
        
        # Set to evaluation mode
        self.model.eval()
        
        # Apply torch.compile if requested
        if self.use_torch_compile and hasattr(torch, 'compile'):
            logger.info(f"Compiling model with mode: {self.compile_mode}")
            self.model = torch.compile(self.model, mode=self.compile_mode)
        
        logger.info("Model loaded successfully")
    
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
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Convert inputs to tensors
        input_tensors = {}
        for name, arr in inputs.items():
            tensor = torch.from_numpy(arr).to(self._device)
            if self._dtype == torch.float16 and tensor.dtype == torch.float32:
                tensor = tensor.half()
            input_tensors[name] = tensor
        
        # Run inference
        with torch.no_grad():
            if len(input_tensors) == 1:
                # Single input
                input_tensor = list(input_tensors.values())[0]
                output = self.model(input_tensor)
            else:
                # Multiple inputs
                output = self.model(**input_tensors)
        
        # Convert outputs to numpy
        outputs = {}
        if isinstance(output, torch.Tensor):
            outputs["output"] = output.cpu().numpy()
        elif isinstance(output, (tuple, list)):
            for i, out in enumerate(output):
                if isinstance(out, torch.Tensor):
                    outputs[f"output_{i}"] = out.cpu().numpy()
        elif isinstance(output, dict):
            for name, out in output.items():
                if isinstance(out, torch.Tensor):
                    outputs[name] = out.cpu().numpy()
        
        return outputs
    
    def warmup(self, iterations: int = 10) -> None:
        """Warm up the engine with dummy inputs."""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        logger.info(f"Warming up PyTorch engine with {iterations} iterations")
        
        # Create dummy input
        # Assuming standard image input shape
        dummy_input = torch.randn(1, 3, 640, 640, device=self._device, dtype=self._dtype)
        
        with torch.no_grad():
            for _ in range(iterations):
                _ = self.model(dummy_input)
        
        # Synchronize CUDA
        if self._device.type == "cuda":
            torch.cuda.synchronize()
        
        logger.info("Warmup complete")
    
    def export_onnx(
        self,
        output_path: Union[str, Path],
        input_shapes: Dict[str, Tuple[int, ...]],
        opset_version: int = 12,
        dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
    ) -> Path:
        """
        Export model to ONNX format.
        
        Args:
            output_path: Path for ONNX model
            input_shapes: Dictionary of input names to shapes
            opset_version: ONNX opset version
            dynamic_axes: Dynamic axes specification
            
        Returns:
            Path to exported model
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Create dummy inputs
        dummy_inputs = {}
        for name, shape in input_shapes.items():
            dummy_inputs[name] = torch.randn(*shape, device=self._device, dtype=self._dtype)
        
        # Export
        if len(dummy_inputs) == 1:
            dummy_input = list(dummy_inputs.values())[0]
            input_names = list(dummy_inputs.keys())
        else:
            dummy_input = tuple(dummy_inputs.values())
            input_names = list(dummy_inputs.keys())
        
        torch.onnx.export(
            self.model,
            dummy_input,
            str(output_path),
            input_names=input_names,
            output_names=["output"],
            opset_version=opset_version,
            dynamic_axes=dynamic_axes,
        )
        
        logger.info(f"Model exported to ONNX: {output_path}")
        return output_path
    
    def export_torchscript(
        self,
        output_path: Union[str, Path],
        input_shape: Tuple[int, ...] = (1, 3, 640, 640),
        use_trace: bool = True,
    ) -> Path:
        """
        Export model to TorchScript format.
        
        Args:
            output_path: Path for TorchScript model
            input_shape: Input shape for tracing
            use_trace: Use tracing (vs scripting)
            
        Returns:
            Path to exported model
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if use_trace:
            dummy_input = torch.randn(*input_shape, device=self._device, dtype=self._dtype)
            traced_model = torch.jit.trace(self.model, dummy_input)
        else:
            traced_model = torch.jit.script(self.model)
        
        traced_model.save(str(output_path))
        
        logger.info(f"Model exported to TorchScript: {output_path}")
        return output_path

