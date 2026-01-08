"""
GPU Utilities

GPU detection, memory management, and monitoring.
"""

from typing import Dict, List, Optional, Any

from loguru import logger

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    import pynvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False


def get_gpu_info() -> List[Dict[str, Any]]:
    """
    Get information about available GPUs.
    
    Returns:
        List of GPU information dictionaries
    """
    gpus = []
    
    if TORCH_AVAILABLE and torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            
            gpu_info = {
                "index": i,
                "name": props.name,
                "total_memory_gb": props.total_memory / (1024**3),
                "compute_capability": f"{props.major}.{props.minor}",
                "multi_processor_count": props.multi_processor_count,
            }
            
            # Get current memory usage
            try:
                allocated = torch.cuda.memory_allocated(i) / (1024**3)
                reserved = torch.cuda.memory_reserved(i) / (1024**3)
                gpu_info["allocated_memory_gb"] = allocated
                gpu_info["reserved_memory_gb"] = reserved
            except:
                pass
            
            gpus.append(gpu_info)
    
    if not gpus:
        logger.warning("No CUDA-capable GPU detected")
    
    return gpus


def get_gpu_memory_usage(device_id: int = 0) -> Dict[str, float]:
    """
    Get current GPU memory usage.
    
    Args:
        device_id: GPU device ID
        
    Returns:
        Dictionary with memory usage info
    """
    if not TORCH_AVAILABLE or not torch.cuda.is_available():
        return {"error": "CUDA not available"}
    
    try:
        allocated = torch.cuda.memory_allocated(device_id) / (1024**3)
        reserved = torch.cuda.memory_reserved(device_id) / (1024**3)
        total = torch.cuda.get_device_properties(device_id).total_memory / (1024**3)
        
        return {
            "allocated_gb": allocated,
            "reserved_gb": reserved,
            "total_gb": total,
            "free_gb": total - reserved,
            "utilization_percent": (reserved / total) * 100,
        }
    except Exception as e:
        return {"error": str(e)}


def set_gpu_memory_limit(
    fraction: float = 0.8,
    device_id: int = 0,
) -> None:
    """
    Set GPU memory limit.
    
    Args:
        fraction: Fraction of GPU memory to use (0-1)
        device_id: GPU device ID
    """
    if not TORCH_AVAILABLE or not torch.cuda.is_available():
        logger.warning("CUDA not available, cannot set memory limit")
        return
    
    try:
        total_memory = torch.cuda.get_device_properties(device_id).total_memory
        limit = int(total_memory * fraction)
        
        torch.cuda.set_per_process_memory_fraction(fraction, device_id)
        
        logger.info(f"Set GPU {device_id} memory limit to {fraction*100:.0f}% "
                   f"({limit / (1024**3):.1f} GB)")
    except Exception as e:
        logger.error(f"Failed to set memory limit: {e}")


def clear_gpu_cache() -> None:
    """Clear GPU memory cache."""
    if TORCH_AVAILABLE and torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info("GPU cache cleared")


def get_optimal_device() -> str:
    """
    Get the optimal device for inference.
    
    Returns:
        Device string ("cuda:0", "cuda:1", or "cpu")
    """
    if not TORCH_AVAILABLE:
        return "cpu"
    
    if not torch.cuda.is_available():
        return "cpu"
    
    # Find GPU with most free memory
    best_device = 0
    max_free = 0
    
    for i in range(torch.cuda.device_count()):
        try:
            props = torch.cuda.get_device_properties(i)
            reserved = torch.cuda.memory_reserved(i)
            free = props.total_memory - reserved
            
            if free > max_free:
                max_free = free
                best_device = i
        except:
            pass
    
    return f"cuda:{best_device}"


class GPUMonitor:
    """
    Real-time GPU monitoring.
    """
    
    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self.history = []
    
    def sample(self) -> Dict[str, float]:
        """Take a sample of GPU metrics."""
        metrics = get_gpu_memory_usage(self.device_id)
        
        if TORCH_AVAILABLE and torch.cuda.is_available():
            # Add GPU utilization if available
            try:
                if NVML_AVAILABLE:
                    pynvml.nvmlInit()
                    handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_id)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    metrics["gpu_utilization"] = util.gpu
                    metrics["memory_utilization"] = util.memory
                    pynvml.nvmlShutdown()
            except:
                pass
        
        self.history.append(metrics)
        return metrics
    
    def get_average(self) -> Dict[str, float]:
        """Get average metrics from history."""
        if not self.history:
            return {}
        
        avg = {}
        for key in self.history[0]:
            if isinstance(self.history[0][key], (int, float)):
                values = [h[key] for h in self.history if key in h]
                avg[key] = sum(values) / len(values)
        
        return avg
    
    def reset(self) -> None:
        """Reset history."""
        self.history = []

