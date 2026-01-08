#!/bin/bash
set -e

# DeepVision Container Entrypoint
# Initializes the environment and runs the specified command

echo "================================================"
echo "  DeepVision - Industrial Computer Vision"
echo "================================================"

# Check NVIDIA GPU availability
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Information:"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
    echo ""
else
    echo "Warning: nvidia-smi not found. Running in CPU mode."
fi

# Check CUDA availability
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CUDA Version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}'); print(f'cuDNN Version: {torch.backends.cudnn.version() if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null || true

# Set up environment
export PYTHONPATH="${PYTHONPATH}:/workspace/src"

# Create necessary directories
mkdir -p /workspace/data /workspace/weights /workspace/outputs /workspace/logs

# Execute the main command
exec "$@"

