"""
Inference Server

FastAPI-based inference server for model deployment.
"""

from typing import Any, Dict, List, Optional, Union
from pathlib import Path
import io
import base64
import time

import numpy as np
from loguru import logger

try:
    from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field
    import uvicorn
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False
    logger.warning("FastAPI not available. Install with: pip install fastapi uvicorn")

try:
    import cv2
    from PIL import Image
except ImportError:
    pass


class InferenceRequest(BaseModel):
    """Request model for inference."""
    image_base64: Optional[str] = Field(None, description="Base64 encoded image")
    image_url: Optional[str] = Field(None, description="URL to image")
    options: Dict[str, Any] = Field(default_factory=dict, description="Inference options")


class DetectionResult(BaseModel):
    """Detection result model."""
    bbox: List[float] = Field(..., description="Bounding box [x1, y1, x2, y2]")
    score: float = Field(..., description="Confidence score")
    class_id: int = Field(..., description="Class ID")
    class_name: str = Field(..., description="Class name")


class InferenceResponse(BaseModel):
    """Response model for inference."""
    success: bool = Field(..., description="Whether inference succeeded")
    inference_time_ms: float = Field(..., description="Inference time in milliseconds")
    results: List[Dict[str, Any]] = Field(default_factory=list, description="Detection/segmentation results")
    error: Optional[str] = Field(None, description="Error message if failed")


class InferenceServer:
    """
    FastAPI Inference Server
    
    Provides REST API for model inference with support for
    various input formats and model types.
    
    Example:
        >>> server = InferenceServer(
        ...     model_path="model.onnx",
        ...     model_type="detection"
        ... )
        >>> server.run(host="0.0.0.0", port=8000)
    """
    
    def __init__(
        self,
        model_path: Union[str, Path],
        model_type: str = "detection",
        engine_type: str = "onnx",
        device: str = "cuda:0",
        precision: str = "fp16",
    ):
        """
        Initialize inference server.
        
        Args:
            model_path: Path to model file
            model_type: Type of model (detection, segmentation, classification)
            engine_type: Inference engine type (pytorch, onnx, tensorrt)
            device: Device to run inference on
            precision: Inference precision
        """
        if not FASTAPI_AVAILABLE:
            raise ImportError("FastAPI is required. Install with: pip install fastapi uvicorn")
        
        self.model_path = Path(model_path)
        self.model_type = model_type
        self.engine_type = engine_type
        self.device = device
        self.precision = precision
        
        self.engine = None
        self.app = self._create_app()
    
    def _create_app(self) -> FastAPI:
        """Create FastAPI application."""
        app = FastAPI(
            title="DeepVision Inference Server",
            description="High-performance inference API for computer vision models",
            version="1.0.0",
        )
        
        @app.on_event("startup")
        async def startup():
            """Load model on startup."""
            self._load_engine()
        
        @app.get("/health")
        async def health_check():
            """Health check endpoint."""
            return {"status": "healthy", "model_loaded": self.engine is not None}
        
        @app.get("/info")
        async def model_info():
            """Get model information."""
            return {
                "model_path": str(self.model_path),
                "model_type": self.model_type,
                "engine_type": self.engine_type,
                "device": self.device,
                "precision": self.precision,
                "input_shapes": self.engine.get_input_shapes() if self.engine else {},
                "output_shapes": self.engine.get_output_shapes() if self.engine else {},
            }
        
        @app.post("/predict", response_model=InferenceResponse)
        async def predict(request: InferenceRequest):
            """Run inference on image."""
            try:
                start_time = time.perf_counter()
                
                # Get image from request
                if request.image_base64:
                    image = self._decode_base64_image(request.image_base64)
                elif request.image_url:
                    image = self._download_image(request.image_url)
                else:
                    raise HTTPException(400, "No image provided")
                
                # Run inference
                results = self._run_inference(image, request.options)
                
                inference_time = (time.perf_counter() - start_time) * 1000
                
                return InferenceResponse(
                    success=True,
                    inference_time_ms=inference_time,
                    results=results,
                )
            
            except Exception as e:
                logger.error(f"Inference error: {e}")
                return InferenceResponse(
                    success=False,
                    inference_time_ms=0,
                    results=[],
                    error=str(e),
                )
        
        @app.post("/predict/file")
        async def predict_file(file: UploadFile = File(...)):
            """Run inference on uploaded file."""
            try:
                start_time = time.perf_counter()
                
                # Read image file
                contents = await file.read()
                image = self._decode_image_bytes(contents)
                
                # Run inference
                results = self._run_inference(image, {})
                
                inference_time = (time.perf_counter() - start_time) * 1000
                
                return InferenceResponse(
                    success=True,
                    inference_time_ms=inference_time,
                    results=results,
                )
            
            except Exception as e:
                logger.error(f"Inference error: {e}")
                return InferenceResponse(
                    success=False,
                    inference_time_ms=0,
                    results=[],
                    error=str(e),
                )
        
        @app.post("/benchmark")
        async def benchmark(iterations: int = 100):
            """Run performance benchmark."""
            if self.engine is None:
                raise HTTPException(500, "Engine not loaded")
            
            results = self.engine.benchmark(
                warmup_iterations=10,
                test_iterations=iterations,
            )
            
            return results
        
        return app
    
    def _load_engine(self) -> None:
        """Load inference engine."""
        logger.info(f"Loading {self.engine_type} engine...")
        
        if self.engine_type == "pytorch":
            from .pytorch_engine import PyTorchEngine
            self.engine = PyTorchEngine(
                self.model_path,
                device=self.device,
                precision=self.precision,
            )
        elif self.engine_type == "onnx":
            from .onnx_engine import ONNXEngine
            self.engine = ONNXEngine(
                self.model_path,
                device=self.device,
                precision=self.precision,
            )
        elif self.engine_type == "tensorrt":
            from .tensorrt_engine import TensorRTEngine
            self.engine = TensorRTEngine(
                self.model_path,
                device=self.device,
                precision=self.precision,
            )
        else:
            raise ValueError(f"Unknown engine type: {self.engine_type}")
        
        self.engine.load_model()
        self.engine.warmup()
        
        logger.info("Engine loaded and warmed up")
    
    def _decode_base64_image(self, base64_str: str) -> np.ndarray:
        """Decode base64 encoded image."""
        image_data = base64.b64decode(base64_str)
        return self._decode_image_bytes(image_data)
    
    def _decode_image_bytes(self, image_bytes: bytes) -> np.ndarray:
        """Decode image from bytes."""
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Failed to decode image")
        return image
    
    def _download_image(self, url: str) -> np.ndarray:
        """Download image from URL."""
        import requests
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        return self._decode_image_bytes(response.content)
    
    def _run_inference(
        self,
        image: np.ndarray,
        options: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Run inference on image."""
        if self.engine is None:
            raise RuntimeError("Engine not loaded")
        
        # Preprocess image (basic preprocessing)
        input_shape = list(self.engine.get_input_shapes().values())[0]
        h, w = input_shape[2], input_shape[3]
        
        # Resize and normalize
        resized = cv2.resize(image, (w, h))
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        normalized = rgb.astype(np.float32) / 255.0
        
        # Transpose to NCHW
        input_array = np.transpose(normalized, (2, 0, 1))
        input_array = np.expand_dims(input_array, 0)
        
        # Get input name
        input_name = list(self.engine.get_input_shapes().keys())[0]
        
        # Run inference
        outputs = self.engine.infer({input_name: input_array})
        
        # Postprocess based on model type
        results = self._postprocess(outputs, image.shape, options)
        
        return results
    
    def _postprocess(
        self,
        outputs: Dict[str, np.ndarray],
        original_shape: tuple,
        options: Dict[str, Any],
    ) -> List[Dict[str, Any]]:
        """Postprocess model outputs."""
        results = []
        
        if self.model_type == "detection":
            # Generic detection postprocessing
            conf_threshold = options.get("conf_threshold", 0.25)
            
            # Assume output format: [batch, num_detections, 6] -> [x1, y1, x2, y2, conf, class]
            output = list(outputs.values())[0]
            
            if output.ndim == 3:
                output = output[0]  # Remove batch dimension
            
            for det in output:
                if len(det) >= 6 and det[4] >= conf_threshold:
                    results.append({
                        "bbox": det[:4].tolist(),
                        "score": float(det[4]),
                        "class_id": int(det[5]),
                        "class_name": f"class_{int(det[5])}",
                    })
        
        elif self.model_type == "classification":
            # Classification postprocessing
            output = list(outputs.values())[0]
            probs = self._softmax(output[0])
            top_k = options.get("top_k", 5)
            
            top_indices = np.argsort(probs)[-top_k:][::-1]
            for idx in top_indices:
                results.append({
                    "class_id": int(idx),
                    "probability": float(probs[idx]),
                })
        
        elif self.model_type == "segmentation":
            # Segmentation postprocessing
            output = list(outputs.values())[0]
            mask = np.argmax(output[0], axis=0)
            
            # Encode mask as base64
            _, buffer = cv2.imencode('.png', mask.astype(np.uint8))
            mask_base64 = base64.b64encode(buffer).decode()
            
            results.append({
                "mask_base64": mask_base64,
                "num_classes": output.shape[1],
            })
        
        return results
    
    def _softmax(self, x: np.ndarray) -> np.ndarray:
        """Compute softmax."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()
    
    def run(
        self,
        host: str = "0.0.0.0",
        port: int = 8000,
        workers: int = 1,
    ) -> None:
        """
        Run the inference server.
        
        Args:
            host: Host to bind to
            port: Port to listen on
            workers: Number of worker processes
        """
        logger.info(f"Starting inference server on {host}:{port}")
        uvicorn.run(
            self.app,
            host=host,
            port=port,
            workers=workers,
        )


def main():
    """Main entry point for inference server."""
    import argparse
    
    parser = argparse.ArgumentParser(description="DeepVision Inference Server")
    parser.add_argument("--model", required=True, help="Path to model file")
    parser.add_argument("--type", default="detection", choices=["detection", "segmentation", "classification"])
    parser.add_argument("--engine", default="onnx", choices=["pytorch", "onnx", "tensorrt"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", default="fp16", choices=["fp32", "fp16", "int8"])
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    
    args = parser.parse_args()
    
    server = InferenceServer(
        model_path=args.model,
        model_type=args.type,
        engine_type=args.engine,
        device=args.device,
        precision=args.precision,
    )
    
    server.run(host=args.host, port=args.port)


if __name__ == "__main__":
    main()

