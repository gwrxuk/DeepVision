"""
Jetson Camera Interface

Camera capture and processing for Jetson devices.
"""

from typing import Any, Callable, Dict, Generator, Optional, Tuple
from threading import Thread
from queue import Queue
import time

import numpy as np
from loguru import logger

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False


class JetsonCamera:
    """
    Camera interface for NVIDIA Jetson devices.
    
    Supports CSI cameras, USB cameras, and IP cameras with
    GStreamer pipelines for optimal performance.
    
    Example:
        >>> camera = JetsonCamera(
        ...     source=0,
        ...     resolution=(1920, 1080),
        ...     framerate=30
        ... )
        >>> camera.start()
        >>> for frame in camera:
        ...     process(frame)
    """
    
    def __init__(
        self,
        source: int = 0,
        resolution: Tuple[int, int] = (1280, 720),
        framerate: int = 30,
        flip_method: int = 0,
        camera_type: str = "csi",
        use_gstreamer: bool = True,
    ):
        """
        Initialize Jetson camera.
        
        Args:
            source: Camera source (device ID or IP/RTSP URL)
            resolution: Capture resolution (width, height)
            framerate: Target framerate
            flip_method: Flip method for CSI camera (0-7)
            camera_type: Camera type (csi, usb, ip)
            use_gstreamer: Use GStreamer pipeline
        """
        if not CV2_AVAILABLE:
            raise ImportError("OpenCV is required for camera capture")
        
        self.source = source
        self.resolution = resolution
        self.framerate = framerate
        self.flip_method = flip_method
        self.camera_type = camera_type
        self.use_gstreamer = use_gstreamer
        
        self.capture = None
        self.running = False
        self.frame_queue = Queue(maxsize=2)
        self.capture_thread = None
        
        # Performance tracking
        self.frame_count = 0
        self.start_time = None
    
    def _get_gstreamer_pipeline(self) -> str:
        """Get GStreamer pipeline string for camera."""
        width, height = self.resolution
        
        if self.camera_type == "csi":
            # NVIDIA CSI camera pipeline
            pipeline = (
                f"nvarguscamerasrc sensor-id={self.source} ! "
                f"video/x-raw(memory:NVMM), "
                f"width=(int){width}, height=(int){height}, "
                f"format=(string)NV12, framerate=(fraction){self.framerate}/1 ! "
                f"nvvidconv flip-method={self.flip_method} ! "
                f"video/x-raw, width=(int){width}, height=(int){height}, "
                f"format=(string)BGRx ! "
                f"videoconvert ! "
                f"video/x-raw, format=(string)BGR ! appsink"
            )
        elif self.camera_type == "usb":
            # USB camera pipeline
            pipeline = (
                f"v4l2src device=/dev/video{self.source} ! "
                f"video/x-raw, width=(int){width}, height=(int){height}, "
                f"framerate=(fraction){self.framerate}/1 ! "
                f"videoconvert ! "
                f"video/x-raw, format=(string)BGR ! appsink"
            )
        else:
            # Default pipeline for other sources
            pipeline = None
        
        return pipeline
    
    def start(self) -> None:
        """Start camera capture."""
        if self.running:
            return
        
        logger.info(f"Starting camera: {self.camera_type} ({self.source})")
        
        # Create capture object
        if self.use_gstreamer and self.camera_type in ["csi", "usb"]:
            pipeline = self._get_gstreamer_pipeline()
            if pipeline:
                self.capture = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
            else:
                self.capture = cv2.VideoCapture(self.source)
        else:
            self.capture = cv2.VideoCapture(self.source)
        
        if not self.capture.isOpened():
            raise RuntimeError(f"Failed to open camera: {self.source}")
        
        # Set properties for non-GStreamer capture
        if not self.use_gstreamer:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
            self.capture.set(cv2.CAP_PROP_FPS, self.framerate)
        
        # Start capture thread
        self.running = True
        self.start_time = time.time()
        self.capture_thread = Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()
        
        logger.info(f"Camera started: {self.resolution[0]}x{self.resolution[1]}@{self.framerate}fps")
    
    def stop(self) -> None:
        """Stop camera capture."""
        self.running = False
        
        if self.capture_thread:
            self.capture_thread.join(timeout=1.0)
        
        if self.capture:
            self.capture.release()
            self.capture = None
        
        logger.info("Camera stopped")
    
    def _capture_loop(self) -> None:
        """Background capture loop."""
        while self.running:
            ret, frame = self.capture.read()
            
            if ret:
                self.frame_count += 1
                
                # Put frame in queue (drop oldest if full)
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except:
                        pass
                
                self.frame_queue.put(frame)
            else:
                logger.warning("Failed to capture frame")
                time.sleep(0.01)
    
    def read(self) -> Optional[np.ndarray]:
        """
        Read a frame from the camera.
        
        Returns:
            Frame as numpy array or None if not available
        """
        try:
            return self.frame_queue.get(timeout=1.0)
        except:
            return None
    
    def __iter__(self) -> Generator[np.ndarray, None, None]:
        """Iterate over frames."""
        while self.running:
            frame = self.read()
            if frame is not None:
                yield frame
    
    def get_fps(self) -> float:
        """Get current FPS."""
        if self.start_time and self.frame_count > 0:
            elapsed = time.time() - self.start_time
            return self.frame_count / elapsed
        return 0.0
    
    def get_info(self) -> Dict[str, Any]:
        """Get camera information."""
        return {
            "source": self.source,
            "camera_type": self.camera_type,
            "resolution": self.resolution,
            "framerate": self.framerate,
            "running": self.running,
            "frame_count": self.frame_count,
            "current_fps": self.get_fps(),
        }
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


def create_video_writer(
    output_path: str,
    resolution: Tuple[int, int],
    framerate: int = 30,
    codec: str = "H264",
) -> cv2.VideoWriter:
    """
    Create video writer for Jetson.
    
    Uses hardware-accelerated encoding when available.
    
    Args:
        output_path: Output video path
        resolution: Video resolution (width, height)
        framerate: Video framerate
        codec: Video codec
        
    Returns:
        VideoWriter object
    """
    # Try hardware-accelerated GStreamer pipeline
    gst_pipeline = (
        f"appsrc ! videoconvert ! "
        f"nvvidconv ! nvv4l2h264enc ! h264parse ! "
        f"matroskamux ! filesink location={output_path}"
    )
    
    writer = cv2.VideoWriter(
        gst_pipeline,
        cv2.CAP_GSTREAMER,
        0,
        float(framerate),
        resolution,
    )
    
    if not writer.isOpened():
        # Fallback to software encoding
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(output_path, fourcc, framerate, resolution)
    
    return writer

