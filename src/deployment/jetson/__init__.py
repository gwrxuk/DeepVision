"""
Jetson Edge Deployment

Utilities for deploying models on NVIDIA Jetson devices.
"""

from .edge_inference import JetsonInference
from .camera import JetsonCamera

__all__ = ["JetsonInference", "JetsonCamera"]

