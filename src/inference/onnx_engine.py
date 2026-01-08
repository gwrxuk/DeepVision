"""
ONNX Runtime Inference Engine

Cross-platform inference using ONNX Runtime with CPU and GPU support.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
from loguru import logger

try:
    import onnxruntime as ort
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    logger.warning("ONNX Runtime not available. Install with: pip install onnxruntime-gpu")

from .base_engine import BaseEngine


class ONNXEngine(BaseEngine):
    """
    ONNX Runtime Inference Engine
    
    Cross-platform inference with support for CPU, CUDA, and TensorRT
    execution providers.
    
    Example:
        >>> engine = ONNXEngine(
        ...     model_path="model.onnx",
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
        providers: Optional[List[str]] = None,
        provider_options: Optional[List[Dict]] = None,
    ):
        """
        Initialize ONNX Runtime engine.
        
        Args:
            model_path: Path to ONNX model file
            device: Device to run inference on
            precision: Inference precision
            providers: List of execution providers
            provider_options: Provider-specific options
        """
        if not ONNX_AVAILABLE:
            raise ImportError("ONNX Runtime is required. Install with: pip install onnxruntime-gpu")
        
        super().__init__(model_path, device, precision)
        
        self.providers = providers
        self.provider_options = provider_options
        self.session: Optional[ort.InferenceSession] = None
        
        # Set up default providers based on device
        if self.providers is None:
            self._setup_default_providers()
    
    def _setup_default_providers(self) -> None:
        """Set up default execution providers based on device."""
        available_providers = ort.get_available_providers()
        
        if "cuda" in self.device.lower():
            # Try CUDA providers
            if "CUDAExecutionProvider" in available_providers:
                device_id = int(self.device.split(":")[-1]) if ":" in self.device else 0
                self.providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                self.provider_options = [
                    {
                        "device_id": device_id,
                        "arena_extend_strategy": "kNextPowerOfTwo",
                        "gpu_mem_limit": 4 * 1024 * 1024 * 1024,  # 4GB
                        "cudnn_conv_algo_search": "EXHAUSTIVE",
                    },
                    {},
                ]
            elif "TensorrtExecutionProvider" in available_providers:
                self.providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
            else:
                logger.warning("CUDA provider not available, falling back to CPU")
                self.providers = ["CPUExecutionProvider"]
        else:
            self.providers = ["CPUExecutionProvider"]
    
    def load_model(self) -> None:
        """Load ONNX model."""
        logger.info(f"Loading ONNX model from {self.model_path}")
        logger.info(f"Using providers: {self.providers}")
        
        # Session options
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        
        # Enable memory pattern for better performance
        sess_options.enable_mem_pattern = True
        sess_options.enable_cpu_mem_arena = True
        
        # Thread settings
        sess_options.intra_op_num_threads = 0  # Auto
        sess_options.inter_op_num_threads = 0  # Auto
        
        # Create session
        if self.provider_options:
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_options,
                providers=self.providers,
                provider_options=self.provider_options,
            )
        else:
            self.session = ort.InferenceSession(
                str(self.model_path),
                sess_options=sess_options,
                providers=self.providers,
            )
        
        # Get input/output information
        for input_info in self.session.get_inputs():
            shape = tuple(d if isinstance(d, int) else 1 for d in input_info.shape)
            self._input_shapes[input_info.name] = shape
            self._input_dtypes[input_info.name] = self._onnx_type_to_numpy(input_info.type)
        
        for output_info in self.session.get_outputs():
            shape = tuple(d if isinstance(d, int) else -1 for d in output_info.shape)
            self._output_shapes[output_info.name] = shape
            self._output_dtypes[output_info.name] = self._onnx_type_to_numpy(output_info.type)
        
        logger.info(f"Model loaded. Inputs: {list(self._input_shapes.keys())}, "
                   f"Outputs: {list(self._output_shapes.keys())}")
    
    def _onnx_type_to_numpy(self, onnx_type: str) -> np.dtype:
        """Convert ONNX type string to numpy dtype."""
        type_map = {
            "tensor(float)": np.float32,
            "tensor(float16)": np.float16,
            "tensor(int64)": np.int64,
            "tensor(int32)": np.int32,
            "tensor(int8)": np.int8,
            "tensor(uint8)": np.uint8,
            "tensor(bool)": np.bool_,
        }
        return type_map.get(onnx_type, np.float32)
    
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
        if self.session is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        # Ensure correct dtypes
        processed_inputs = {}
        for name, arr in inputs.items():
            expected_dtype = self._input_dtypes.get(name, np.float32)
            if arr.dtype != expected_dtype:
                arr = arr.astype(expected_dtype)
            processed_inputs[name] = arr
        
        # Run inference
        output_names = [o.name for o in self.session.get_outputs()]
        results = self.session.run(output_names, processed_inputs)
        
        # Build output dictionary
        outputs = {}
        for name, result in zip(output_names, results):
            outputs[name] = result
        
        return outputs
    
    def warmup(self, iterations: int = 10) -> None:
        """Warm up the engine with dummy inputs."""
        if self.session is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        logger.info(f"Warming up ONNX engine with {iterations} iterations")
        
        # Create dummy inputs
        dummy_inputs = {}
        for name, shape in self._input_shapes.items():
            dtype = self._input_dtypes.get(name, np.float32)
            # Replace dynamic dimensions with reasonable values
            shape = tuple(s if s > 0 else 1 for s in shape)
            dummy_inputs[name] = np.random.rand(*shape).astype(dtype)
        
        for _ in range(iterations):
            _ = self.infer(dummy_inputs)
        
        logger.info("Warmup complete")
    
    def get_model_metadata(self) -> Dict[str, Any]:
        """Get model metadata."""
        if self.session is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        metadata = self.session.get_modelmeta()
        return {
            "description": metadata.description,
            "domain": metadata.domain,
            "graph_description": metadata.graph_description,
            "graph_name": metadata.graph_name,
            "producer_name": metadata.producer_name,
            "version": metadata.version,
        }
    
    @staticmethod
    def simplify_model(
        input_path: Union[str, Path],
        output_path: Union[str, Path],
    ) -> Path:
        """
        Simplify ONNX model using onnx-simplifier.
        
        Args:
            input_path: Path to input ONNX model
            output_path: Path for simplified model
            
        Returns:
            Path to simplified model
        """
        try:
            import onnx
            from onnxsim import simplify
        except ImportError:
            raise ImportError("onnx and onnxsim are required. Install with: pip install onnx onnxsim")
        
        input_path = Path(input_path)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Load and simplify
        model = onnx.load(str(input_path))
        simplified_model, check = simplify(model)
        
        if not check:
            logger.warning("Simplified model validation failed")
        
        onnx.save(simplified_model, str(output_path))
        logger.info(f"Simplified model saved to {output_path}")
        
        return output_path

