# DeepVision Development Container
# GPU-enabled container with PyTorch, TensorFlow, and computer vision tools

FROM nvidia/cuda:12.1-cudnn8-devel-ubuntu22.04

LABEL maintainer="DeepVision Team"
LABEL version="1.0"
LABEL description="Deep Learning Computer Vision Development Environment"

# Prevent interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC

# CUDA environment variables
ENV CUDA_HOME=/usr/local/cuda
ENV PATH=${CUDA_HOME}/bin:${PATH}
ENV LD_LIBRARY_PATH=${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}

# Python environment
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    # Build tools
    build-essential \
    cmake \
    ninja-build \
    pkg-config \
    # Python
    python3.10 \
    python3.10-dev \
    python3.10-venv \
    python3-pip \
    # Image and video libraries
    libopencv-dev \
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    libxvidcore-dev \
    libx264-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    libatlas-base-dev \
    # GUI support for PyQt
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libfontconfig1 \
    libice6 \
    # Qt dependencies for PyQt5
    qt5-qmake \
    qtbase5-dev \
    libqt5gui5 \
    libqt5core5a \
    libqt5widgets5 \
    # Utilities
    git \
    wget \
    curl \
    unzip \
    vim \
    htop \
    # FFmpeg for video processing
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.10 as default
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1 && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1

# Upgrade pip
RUN python -m pip install --upgrade pip setuptools wheel

# Create working directory
WORKDIR /workspace

# Copy requirements first for better caching
COPY requirements.txt /workspace/
COPY requirements-dev.txt /workspace/

# Install Python dependencies
RUN pip install -r requirements.txt && \
    pip install -r requirements-dev.txt

# Install PyTorch with CUDA support
RUN pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install TensorFlow with GPU support
RUN pip install tensorflow[and-cuda]

# Install ONNX Runtime with GPU support
RUN pip install onnxruntime-gpu

# Install TensorRT Python bindings
RUN pip install tensorrt

# Copy the project source code
COPY . /workspace/

# Create directories for data and weights
RUN mkdir -p /workspace/data /workspace/weights /workspace/outputs

# Set up entrypoint
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# Expose ports for Jupyter and inference server
EXPOSE 8888 8000 5000

# Default command
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]

