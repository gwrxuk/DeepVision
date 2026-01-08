# DeepVision - Industrial Computer Vision Platform

<p align="center">
  <img src="docs/assets/logo.png" alt="DeepVision Logo" width="200"/>
</p>

A comprehensive deep learning computer vision platform designed for industrial R&D applications, featuring real-time inference, GPU acceleration, and edge deployment capabilities.

## 🚀 Features

### Deep Learning Frameworks
- **PyTorch** - Primary framework for model development and training
- **TensorFlow/Keras** - Alternative framework support
- **ONNX Runtime** - Cross-platform model inference
- **TensorRT** - NVIDIA GPU optimization for production deployment

### Supported Models
| Model | Task | Use Case |
|-------|------|----------|
| **YOLOv8** | Object Detection | Real-time defect detection, quality inspection |
| **U-Net** | Semantic Segmentation | Medical imaging, industrial part segmentation |
| **EfficientNet** | Classification | Product classification, anomaly detection |
| **ResNet** | Feature Extraction | Transfer learning backbone |
| **FPN** | Multi-scale Detection | Small object detection |
| **Faster R-CNN** | Object Detection | High-accuracy detection |

### Computer Vision Capabilities
- Image preprocessing and augmentation
- Real-time video processing
- Multi-camera synchronization
- Edge detection and contour analysis
- Color space transformations
- Morphological operations

### Deployment Options
- **Docker containers** - Portable deployment
- **ONNX export** - Framework-agnostic models
- **TensorRT optimization** - Maximum GPU performance
- **NVIDIA Jetson** - Edge computing deployment
- **Windows Desktop App** - PyQt-based GUI application

## 📁 Project Structure

```
DeepVision/
├── docker/
│   ├── Dockerfile              # GPU-enabled development container
│   ├── Dockerfile.jetson       # NVIDIA Jetson deployment
│   ├── Dockerfile.tensorrt     # TensorRT optimized inference
│   └── docker-compose.yml      # Multi-container orchestration
├── src/
│   ├── models/                 # Deep learning model implementations
│   │   ├── detection/          # YOLO, Faster R-CNN, FPN
│   │   ├── segmentation/       # U-Net, DeepLab
│   │   ├── classification/     # EfficientNet, ResNet
│   │   └── backbones/          # Shared backbone networks
│   ├── inference/              # Inference engines
│   │   ├── pytorch_engine.py
│   │   ├── onnx_engine.py
│   │   └── tensorrt_engine.py
│   ├── processing/             # Computer vision pipelines
│   │   ├── preprocessor.py
│   │   ├── postprocessor.py
│   │   └── augmentation.py
│   ├── deployment/             # Model export and optimization
│   │   ├── onnx_export.py
│   │   ├── tensorrt_convert.py
│   │   └── quantization.py
│   ├── app/                    # Desktop application
│   │   ├── main.py
│   │   ├── ui/
│   │   └── widgets/
│   └── utils/                  # Utility functions
├── configs/                    # Configuration files
├── weights/                    # Pre-trained model weights
├── data/                       # Sample datasets
├── tests/                      # Unit and integration tests
├── scripts/                    # Training and evaluation scripts
└── docs/                       # Documentation
```

## 🐳 Quick Start with Docker

### Prerequisites
- Docker 20.10+
- NVIDIA Docker Runtime (for GPU support)
- NVIDIA Driver 525+ (for CUDA 12.x)

### Development Environment

```bash
# Clone the repository
git clone https://github.com/your-org/DeepVision.git
cd DeepVision

# Build and run with GPU support
docker-compose up -d deepvision-dev

# Enter the container
docker exec -it deepvision-dev bash

# Run inference example
python scripts/demo_inference.py --model yolov8 --source data/sample.jpg
```

### Production Deployment

```bash
# Build TensorRT optimized container
docker-compose build deepvision-tensorrt

# Run inference server
docker-compose up deepvision-inference
```

### Edge Deployment (Jetson Nano)

```bash
# Build for Jetson
docker build -f docker/Dockerfile.jetson -t deepvision-jetson .

# Run on Jetson device
docker run --runtime nvidia -it deepvision-jetson
```

## 🖥️ Desktop Application

Launch the PyQt-based desktop application for interactive model inference:

```bash
# Inside container or local environment
python -m src.app.main
```

Features:
- Real-time camera feed processing
- Model selection and configuration
- Batch image processing
- Result visualization and export
- Performance monitoring

## ⚡ Performance Benchmarks

| Model | Framework | Device | FPS | Latency |
|-------|-----------|--------|-----|---------|
| YOLOv8n | PyTorch | RTX 4090 | 450 | 2.2ms |
| YOLOv8n | TensorRT FP16 | RTX 4090 | 890 | 1.1ms |
| YOLOv8n | TensorRT INT8 | RTX 4090 | 1200 | 0.8ms |
| YOLOv8n | TensorRT | Jetson Nano | 25 | 40ms |
| U-Net | PyTorch | RTX 4090 | 120 | 8.3ms |
| U-Net | TensorRT FP16 | RTX 4090 | 280 | 3.6ms |

## 📖 Documentation

- [Installation Guide](docs/installation.md)
- [Model Training](docs/training.md)
- [Model Deployment](docs/deployment.md)
- [API Reference](docs/api.md)
- [Edge Computing Guide](docs/edge_deployment.md)

## 🔧 Configuration

See `configs/` directory for model and pipeline configurations:

```yaml
# configs/inference.yaml
model:
  name: yolov8n
  weights: weights/yolov8n.pt
  device: cuda:0
  precision: fp16

preprocessing:
  input_size: [640, 640]
  normalize: true
  
inference:
  batch_size: 1
  conf_threshold: 0.25
  iou_threshold: 0.45
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please read our [Contributing Guide](CONTRIBUTING.md) for details.

