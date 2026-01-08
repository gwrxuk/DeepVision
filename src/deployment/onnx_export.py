"""
ONNX Model Export

Utilities for exporting PyTorch models to ONNX format.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
from pathlib import Path

import numpy as np
from loguru import logger

import torch
import torch.nn as nn

try:
    import onnx
    from onnxsim import simplify
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False
    logger.warning("ONNX tools not available. Install with: pip install onnx onnxsim")


class ONNXExporter:
    """
    ONNX Model Exporter
    
    Export PyTorch models to ONNX format with optimization
    and validation.
    
    Example:
        >>> exporter = ONNXExporter()
        >>> exporter.export(
        ...     model=my_model,
        ...     output_path="model.onnx",
        ...     input_shapes={"input": (1, 3, 640, 640)}
        ... )
    """
    
    def __init__(
        self,
        opset_version: int = 12,
        do_simplify: bool = True,
        do_validate: bool = True,
    ):
        """
        Initialize ONNX exporter.
        
        Args:
            opset_version: ONNX opset version
            do_simplify: Simplify exported model
            do_validate: Validate exported model
        """
        if not ONNX_AVAILABLE:
            raise ImportError("ONNX tools required. Install with: pip install onnx onnxsim")
        
        self.opset_version = opset_version
        self.do_simplify = do_simplify
        self.do_validate = do_validate
    
    def export(
        self,
        model: nn.Module,
        output_path: Union[str, Path],
        input_shapes: Dict[str, Tuple[int, ...]],
        input_names: Optional[List[str]] = None,
        output_names: Optional[List[str]] = None,
        dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
        device: str = "cuda:0",
        half: bool = False,
    ) -> Path:
        """
        Export PyTorch model to ONNX.
        
        Args:
            model: PyTorch model to export
            output_path: Path for exported ONNX file
            input_shapes: Dictionary of input names to shapes
            input_names: List of input names
            output_names: List of output names
            dynamic_axes: Dynamic axes specification
            device: Device for export
            half: Export in FP16
            
        Returns:
            Path to exported model
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Exporting model to ONNX: {output_path}")
        
        # Prepare model
        model = model.to(device)
        if half:
            model = model.half()
        model.eval()
        
        # Create dummy inputs
        dtype = torch.float16 if half else torch.float32
        dummy_inputs = {}
        for name, shape in input_shapes.items():
            dummy_inputs[name] = torch.randn(*shape, device=device, dtype=dtype)
        
        # Set default names
        if input_names is None:
            input_names = list(input_shapes.keys())
        if output_names is None:
            output_names = ["output"]
        
        # Create default dynamic axes for batch dimension
        if dynamic_axes is None:
            dynamic_axes = {}
            for name in input_names:
                dynamic_axes[name] = {0: "batch"}
            for name in output_names:
                dynamic_axes[name] = {0: "batch"}
        
        # Export
        if len(dummy_inputs) == 1:
            dummy_input = list(dummy_inputs.values())[0]
        else:
            dummy_input = tuple(dummy_inputs.values())
        
        with torch.no_grad():
            torch.onnx.export(
                model,
                dummy_input,
                str(output_path),
                input_names=input_names,
                output_names=output_names,
                opset_version=self.opset_version,
                dynamic_axes=dynamic_axes,
                do_constant_folding=True,
                verbose=False,
            )
        
        logger.info("ONNX export complete")
        
        # Simplify
        if self.do_simplify:
            output_path = self.simplify(output_path)
        
        # Validate
        if self.do_validate:
            self.validate(output_path)
        
        return output_path
    
    def simplify(
        self,
        model_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
    ) -> Path:
        """
        Simplify ONNX model.
        
        Args:
            model_path: Path to input ONNX model
            output_path: Path for simplified model (overwrites if None)
            
        Returns:
            Path to simplified model
        """
        model_path = Path(model_path)
        output_path = Path(output_path) if output_path else model_path
        
        logger.info("Simplifying ONNX model...")
        
        # Load model
        model = onnx.load(str(model_path))
        
        # Simplify
        simplified_model, check = simplify(model)
        
        if not check:
            logger.warning("Simplified model validation failed, using original")
            return model_path
        
        # Save
        onnx.save(simplified_model, str(output_path))
        
        # Compare sizes
        original_size = model_path.stat().st_size / (1024 * 1024)
        simplified_size = output_path.stat().st_size / (1024 * 1024)
        
        logger.info(f"Model simplified: {original_size:.2f}MB -> {simplified_size:.2f}MB")
        
        return output_path
    
    def validate(self, model_path: Union[str, Path]) -> bool:
        """
        Validate ONNX model.
        
        Args:
            model_path: Path to ONNX model
            
        Returns:
            True if valid
        """
        model_path = Path(model_path)
        
        logger.info("Validating ONNX model...")
        
        # Load and check model
        model = onnx.load(str(model_path))
        
        try:
            onnx.checker.check_model(model)
            logger.info("Model validation passed")
            return True
        except Exception as e:
            logger.error(f"Model validation failed: {e}")
            return False
    
    def get_model_info(self, model_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Get information about ONNX model.
        
        Args:
            model_path: Path to ONNX model
            
        Returns:
            Dictionary with model information
        """
        model = onnx.load(str(model_path))
        
        inputs = []
        for inp in model.graph.input:
            shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
            inputs.append({
                "name": inp.name,
                "shape": shape,
                "dtype": str(inp.type.tensor_type.elem_type),
            })
        
        outputs = []
        for out in model.graph.output:
            shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
            outputs.append({
                "name": out.name,
                "shape": shape,
                "dtype": str(out.type.tensor_type.elem_type),
            })
        
        return {
            "opset_version": model.opset_import[0].version,
            "producer_name": model.producer_name,
            "producer_version": model.producer_version,
            "inputs": inputs,
            "outputs": outputs,
            "num_nodes": len(model.graph.node),
        }

