#!/usr/bin/env python3
"""
Model Export Script

Export PyTorch models to ONNX and TensorRT formats.
"""

import argparse
from pathlib import Path
import sys

from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.detection import YOLODetector
from src.deployment import ONNXExporter, TensorRTConverter
from src.utils import setup_logger


def export_yolo_model(
    model_size: str,
    output_dir: str,
    export_onnx: bool = True,
    export_trt: bool = True,
    precision: str = "fp16",
    input_size: tuple = (640, 640),
) -> None:
    """Export YOLO model to various formats."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Exporting YOLOv8{model_size} model")
    
    # Initialize model
    model = YOLODetector(model_size=model_size)
    
    # Export to ONNX
    if export_onnx:
        onnx_path = output_dir / f"yolov8{model_size}.onnx"
        logger.info(f"Exporting to ONNX: {onnx_path}")
        
        model.export_onnx(
            output_path=onnx_path,
            input_size=input_size,
            opset_version=12,
            simplify=True,
            dynamic=False,
        )
        
        logger.info(f"ONNX model saved: {onnx_path}")
        logger.info(f"ONNX model size: {onnx_path.stat().st_size / 1024 / 1024:.2f} MB")
    
    # Export to TensorRT
    if export_trt:
        onnx_path = output_dir / f"yolov8{model_size}.onnx"
        engine_path = output_dir / f"yolov8{model_size}_{precision}.engine"
        
        if not onnx_path.exists():
            logger.error(f"ONNX model not found: {onnx_path}")
            logger.info("Export to ONNX first before TensorRT")
            return
        
        logger.info(f"Converting to TensorRT: {engine_path}")
        
        converter = TensorRTConverter(
            precision=precision,
            workspace_size_gb=4,
        )
        
        converter.convert(
            onnx_path=onnx_path,
            engine_path=engine_path,
        )
        
        logger.info(f"TensorRT engine saved: {engine_path}")
        logger.info(f"TensorRT engine size: {engine_path.stat().st_size / 1024 / 1024:.2f} MB")
        
        # Benchmark
        logger.info("Running benchmark...")
        results = converter.benchmark_engine(
            engine_path=engine_path,
            input_shapes={"images": (1, 3, *input_size)},
            test_iterations=100,
        )
        
        logger.info(f"Benchmark results:")
        logger.info(f"  Latency: {results['avg_latency_ms']:.2f} ms")
        logger.info(f"  FPS: {results['fps']:.1f}")


def main():
    parser = argparse.ArgumentParser(description="DeepVision Model Export")
    parser.add_argument(
        "--model", "-m",
        default="n",
        choices=["n", "s", "m", "l", "x"],
        help="YOLO model size"
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="weights/exported",
        help="Output directory"
    )
    parser.add_argument(
        "--format", "-f",
        default="all",
        choices=["onnx", "tensorrt", "all"],
        help="Export format"
    )
    parser.add_argument(
        "--precision", "-p",
        default="fp16",
        choices=["fp32", "fp16", "int8"],
        help="Precision for TensorRT"
    )
    parser.add_argument(
        "--input-size",
        type=int,
        nargs=2,
        default=[640, 640],
        help="Input size (height width)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger(log_level="INFO")
    
    logger.info("DeepVision Model Export")
    
    export_onnx = args.format in ["onnx", "all"]
    export_trt = args.format in ["tensorrt", "all"]
    
    export_yolo_model(
        model_size=args.model,
        output_dir=args.output_dir,
        export_onnx=export_onnx,
        export_trt=export_trt,
        precision=args.precision,
        input_size=tuple(args.input_size),
    )
    
    logger.info("Export complete!")


if __name__ == "__main__":
    main()

