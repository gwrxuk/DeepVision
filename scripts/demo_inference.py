#!/usr/bin/env python3
"""
Demo Inference Script

Demonstrates model inference on images and videos.
"""

import argparse
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from loguru import logger

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.detection import YOLODetector
from src.processing.postprocessor import Visualizer
from src.utils import setup_logger


def run_image_inference(
    model: YOLODetector,
    image_path: str,
    output_path: str,
    show: bool = True,
) -> None:
    """Run inference on a single image."""
    logger.info(f"Processing: {image_path}")
    
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        logger.error(f"Failed to load image: {image_path}")
        return
    
    # Run inference
    start = time.perf_counter()
    detections = model.predict(image)
    inference_time = (time.perf_counter() - start) * 1000
    
    logger.info(f"Found {len(detections)} detections in {inference_time:.1f}ms")
    
    # Draw results
    result_image = Visualizer.draw_detections(image, detections)
    
    # Add FPS overlay
    fps_text = f"FPS: {1000/inference_time:.1f}"
    cv2.putText(
        result_image, fps_text, (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
    )
    
    # Save result
    if output_path:
        cv2.imwrite(output_path, result_image)
        logger.info(f"Saved result to: {output_path}")
    
    # Display
    if show:
        cv2.imshow("DeepVision Demo", result_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    # Print detections
    for det in detections:
        logger.info(f"  {det['class_name']}: {det['score']:.2%}")


def run_video_inference(
    model: YOLODetector,
    video_path: str,
    output_path: str = None,
    show: bool = True,
) -> None:
    """Run inference on video."""
    logger.info(f"Processing video: {video_path}")
    
    # Open video
    cap = cv2.VideoCapture(video_path if video_path != "0" else 0)
    if not cap.isOpened():
        logger.error(f"Failed to open video: {video_path}")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    logger.info(f"Video: {width}x{height} @ {fps}fps")
    
    # Setup writer
    writer = None
    if output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Process frames
    frame_count = 0
    total_time = 0
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Run inference
            start = time.perf_counter()
            detections = model.predict(frame)
            inference_time = (time.perf_counter() - start) * 1000
            total_time += inference_time
            
            # Draw results
            result_frame = Visualizer.draw_detections(frame, detections)
            
            # Add FPS overlay
            avg_fps = 1000 * frame_count / total_time
            fps_text = f"FPS: {avg_fps:.1f} | Detections: {len(detections)}"
            cv2.putText(
                result_frame, fps_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
            )
            
            # Write frame
            if writer:
                writer.write(result_frame)
            
            # Display
            if show:
                cv2.imshow("DeepVision Demo", result_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
    
    avg_time = total_time / frame_count
    logger.info(f"Processed {frame_count} frames")
    logger.info(f"Average: {avg_time:.1f}ms ({1000/avg_time:.1f} FPS)")


def main():
    parser = argparse.ArgumentParser(description="DeepVision Demo Inference")
    parser.add_argument(
        "--model", "-m",
        default="yolov8n",
        choices=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"],
        help="Model to use"
    )
    parser.add_argument(
        "--source", "-s",
        required=True,
        help="Input source (image path, video path, or '0' for webcam)"
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output path for results"
    )
    parser.add_argument(
        "--conf", "-c",
        type=float,
        default=0.25,
        help="Confidence threshold"
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Device to use (cuda:0, cuda:1, cpu)"
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Don't display results"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logger(log_level="INFO")
    
    logger.info("DeepVision Demo Inference")
    logger.info(f"Model: {args.model}")
    logger.info(f"Source: {args.source}")
    logger.info(f"Device: {args.device}")
    
    # Initialize model
    logger.info("Loading model...")
    model = YOLODetector(
        model_size=args.model.replace("yolov8", ""),
        conf_threshold=args.conf,
        device=args.device,
    )
    
    # Determine source type
    source = args.source
    if source == "0" or source.isdigit():
        # Webcam
        run_video_inference(model, source, args.output, not args.no_show)
    elif Path(source).suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
        # Video file
        run_video_inference(model, source, args.output, not args.no_show)
    else:
        # Image
        run_image_inference(model, source, args.output, not args.no_show)
    
    logger.info("Done!")


if __name__ == "__main__":
    main()

