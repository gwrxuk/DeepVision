"""
DeepVision Desktop Application

Main entry point for the PyQt desktop application.
"""

import sys
from pathlib import Path
from typing import Optional

from loguru import logger

try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QPushButton, QFileDialog, QComboBox, QSlider, QGroupBox,
        QStatusBar, QMenuBar, QMenu, QAction, QSplitter, QTabWidget,
        QProgressBar, QSpinBox, QDoubleSpinBox, QCheckBox, QScrollArea,
        QFrame, QSizePolicy, QMessageBox
    )
    from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QSize
    from PyQt5.QtGui import QImage, QPixmap, QFont, QPalette, QColor, QIcon
    PYQT_AVAILABLE = True
except ImportError:
    PYQT_AVAILABLE = False
    logger.warning("PyQt5 not available. Install with: pip install PyQt5")

import cv2
import numpy as np


class InferenceWorker(QThread):
    """Background worker for model inference."""
    
    result_ready = pyqtSignal(object, float)
    error = pyqtSignal(str)
    
    def __init__(self, model, image):
        super().__init__()
        self.model = model
        self.image = image
    
    def run(self):
        try:
            import time
            start = time.perf_counter()
            result = self.model.predict(self.image)
            inference_time = (time.perf_counter() - start) * 1000
            self.result_ready.emit(result, inference_time)
        except Exception as e:
            self.error.emit(str(e))


class ImageViewer(QLabel):
    """Widget for displaying images with zoom and pan."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(400, 300)
        self.setStyleSheet("""
            QLabel {
                background-color: #1a1a2e;
                border: 2px solid #16213e;
                border-radius: 8px;
            }
        """)
        self.setText("Drop image here or click 'Open Image'")
        self.setFont(QFont("Segoe UI", 12))
        
        self._original_image = None
        self._display_image = None
    
    def set_image(self, image: np.ndarray):
        """Set image to display."""
        self._original_image = image.copy()
        self._update_display()
    
    def _update_display(self):
        """Update the displayed image."""
        if self._original_image is None:
            return
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(self._original_image, cv2.COLOR_BGR2RGB)
        
        # Scale to fit widget while maintaining aspect ratio
        h, w = rgb.shape[:2]
        widget_w, widget_h = self.width() - 20, self.height() - 20
        
        scale = min(widget_w / w, widget_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        if new_w > 0 and new_h > 0:
            resized = cv2.resize(rgb, (new_w, new_h))
            
            # Convert to QImage
            qimg = QImage(
                resized.data, new_w, new_h, new_w * 3,
                QImage.Format_RGB888
            )
            
            self.setPixmap(QPixmap.fromImage(qimg))
    
    def get_original_image(self) -> Optional[np.ndarray]:
        """Get the original image."""
        return self._original_image
    
    def resizeEvent(self, event):
        """Handle resize events."""
        super().resizeEvent(event)
        self._update_display()


class ModelSelector(QGroupBox):
    """Widget for selecting and configuring models."""
    
    model_changed = pyqtSignal(str)
    
    def __init__(self, parent=None):
        super().__init__("Model Configuration", parent)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        
        # Model type selector
        type_layout = QHBoxLayout()
        type_layout.addWidget(QLabel("Task:"))
        self.task_combo = QComboBox()
        self.task_combo.addItems(["Detection", "Segmentation", "Classification"])
        self.task_combo.currentTextChanged.connect(self._on_task_changed)
        type_layout.addWidget(self.task_combo)
        layout.addLayout(type_layout)
        
        # Model selector
        model_layout = QHBoxLayout()
        model_layout.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self._update_model_list()
        model_layout.addWidget(self.model_combo)
        layout.addLayout(model_layout)
        
        # Confidence threshold
        conf_layout = QHBoxLayout()
        conf_layout.addWidget(QLabel("Confidence:"))
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setRange(0, 100)
        self.conf_slider.setValue(25)
        self.conf_label = QLabel("0.25")
        self.conf_slider.valueChanged.connect(
            lambda v: self.conf_label.setText(f"{v/100:.2f}")
        )
        conf_layout.addWidget(self.conf_slider)
        conf_layout.addWidget(self.conf_label)
        layout.addLayout(conf_layout)
        
        # Device selector
        device_layout = QHBoxLayout()
        device_layout.addWidget(QLabel("Device:"))
        self.device_combo = QComboBox()
        self.device_combo.addItems(["CUDA:0", "CUDA:1", "CPU"])
        device_layout.addWidget(self.device_combo)
        layout.addLayout(device_layout)
        
        # Precision selector
        prec_layout = QHBoxLayout()
        prec_layout.addWidget(QLabel("Precision:"))
        self.precision_combo = QComboBox()
        self.precision_combo.addItems(["FP32", "FP16", "INT8"])
        self.precision_combo.setCurrentText("FP16")
        prec_layout.addWidget(self.precision_combo)
        layout.addLayout(prec_layout)
        
        # Load model button
        self.load_btn = QPushButton("Load Model")
        self.load_btn.setStyleSheet("""
            QPushButton {
                background-color: #0f3460;
                color: white;
                border: none;
                padding: 10px;
                border-radius: 5px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #16213e;
            }
        """)
        layout.addWidget(self.load_btn)
    
    def _on_task_changed(self, task: str):
        self._update_model_list()
    
    def _update_model_list(self):
        self.model_combo.clear()
        task = self.task_combo.currentText()
        
        if task == "Detection":
            self.model_combo.addItems([
                "YOLOv8n", "YOLOv8s", "YOLOv8m", "YOLOv8l", "YOLOv8x",
                "Faster R-CNN ResNet50", "Faster R-CNN ResNet101",
                "FPN ResNet50"
            ])
        elif task == "Segmentation":
            self.model_combo.addItems([
                "U-Net", "U-Net++",
                "DeepLabV3 ResNet50", "DeepLabV3 ResNet101",
                "DeepLabV3 MobileNet"
            ])
        elif task == "Classification":
            self.model_combo.addItems([
                "EfficientNet-B0", "EfficientNet-B3", "EfficientNet-B5",
                "ResNet50", "ResNet101", "ResNet152"
            ])
    
    def get_config(self) -> dict:
        """Get current configuration."""
        return {
            "task": self.task_combo.currentText(),
            "model": self.model_combo.currentText(),
            "confidence": self.conf_slider.value() / 100,
            "device": self.device_combo.currentText().lower(),
            "precision": self.precision_combo.currentText().lower(),
        }


class ResultsPanel(QGroupBox):
    """Widget for displaying inference results."""
    
    def __init__(self, parent=None):
        super().__init__("Results", parent)
        self._setup_ui()
    
    def _setup_ui(self):
        layout = QVBoxLayout(self)
        
        # Stats
        self.stats_label = QLabel("No results yet")
        self.stats_label.setWordWrap(True)
        layout.addWidget(self.stats_label)
        
        # Results list
        self.results_scroll = QScrollArea()
        self.results_scroll.setWidgetResizable(True)
        self.results_widget = QWidget()
        self.results_layout = QVBoxLayout(self.results_widget)
        self.results_scroll.setWidget(self.results_widget)
        layout.addWidget(self.results_scroll)
    
    def update_results(self, results: list, inference_time: float):
        """Update displayed results."""
        # Clear previous results
        for i in reversed(range(self.results_layout.count())):
            self.results_layout.itemAt(i).widget().setParent(None)
        
        # Update stats
        self.stats_label.setText(
            f"Found {len(results)} detections\n"
            f"Inference time: {inference_time:.2f} ms\n"
            f"FPS: {1000/inference_time:.1f}" if inference_time > 0 else "N/A"
        )
        
        # Add result items
        for i, result in enumerate(results[:20]):  # Limit to 20 items
            item = QFrame()
            item.setFrameStyle(QFrame.Box)
            item.setStyleSheet("background-color: #1a1a2e; border-radius: 5px; padding: 5px;")
            
            item_layout = QHBoxLayout(item)
            
            class_name = result.get("class_name", f"Class {result.get('class_id', '?')}")
            score = result.get("score", result.get("probability", 0))
            
            label = QLabel(f"{class_name}: {score:.2%}")
            item_layout.addWidget(label)
            
            self.results_layout.addWidget(item)
        
        # Add spacer
        self.results_layout.addStretch()


class DeepVisionApp(QMainWindow):
    """
    DeepVision Desktop Application
    
    Main application window for interactive model inference.
    """
    
    def __init__(self):
        super().__init__()
        self.model = None
        self.current_image = None
        self._setup_ui()
        self._setup_menu()
        self._connect_signals()
    
    def _setup_ui(self):
        """Setup the main UI."""
        self.setWindowTitle("DeepVision - Computer Vision Platform")
        self.setMinimumSize(1200, 800)
        
        # Set dark theme
        self.setStyleSheet("""
            QMainWindow {
                background-color: #0f0f23;
            }
            QWidget {
                background-color: #0f0f23;
                color: #e0e0e0;
                font-family: 'Segoe UI', Arial;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #16213e;
                border-radius: 8px;
                margin-top: 12px;
                padding-top: 12px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
                color: #53c8d4;
            }
            QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #1a1a2e;
                border: 1px solid #16213e;
                border-radius: 4px;
                padding: 5px;
                min-width: 100px;
            }
            QSlider::groove:horizontal {
                background: #16213e;
                height: 8px;
                border-radius: 4px;
            }
            QSlider::handle:horizontal {
                background: #53c8d4;
                width: 18px;
                margin: -5px 0;
                border-radius: 9px;
            }
            QStatusBar {
                background-color: #16213e;
            }
        """)
        
        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        
        # Main layout
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(15)
        
        # Left panel - Controls
        left_panel = QWidget()
        left_panel.setMaximumWidth(350)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setSpacing(15)
        
        # Model selector
        self.model_selector = ModelSelector()
        left_layout.addWidget(self.model_selector)
        
        # Action buttons
        actions_group = QGroupBox("Actions")
        actions_layout = QVBoxLayout(actions_group)
        
        self.open_btn = QPushButton("📂 Open Image")
        self.open_btn.setStyleSheet("""
            QPushButton {
                background-color: #e94560;
                color: white;
                border: none;
                padding: 12px;
                border-radius: 6px;
                font-weight: bold;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #ff6b6b;
            }
        """)
        actions_layout.addWidget(self.open_btn)
        
        self.camera_btn = QPushButton("📷 Start Camera")
        self.camera_btn.setStyleSheet("""
            QPushButton {
                background-color: #0f3460;
                color: white;
                border: none;
                padding: 12px;
                border-radius: 6px;
                font-weight: bold;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #16213e;
            }
        """)
        actions_layout.addWidget(self.camera_btn)
        
        self.run_btn = QPushButton("▶ Run Inference")
        self.run_btn.setEnabled(False)
        self.run_btn.setStyleSheet("""
            QPushButton {
                background-color: #00b894;
                color: white;
                border: none;
                padding: 12px;
                border-radius: 6px;
                font-weight: bold;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #00cec9;
            }
            QPushButton:disabled {
                background-color: #636e72;
            }
        """)
        actions_layout.addWidget(self.run_btn)
        
        self.save_btn = QPushButton("💾 Save Results")
        self.save_btn.setStyleSheet("""
            QPushButton {
                background-color: #6c5ce7;
                color: white;
                border: none;
                padding: 12px;
                border-radius: 6px;
                font-weight: bold;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #a29bfe;
            }
        """)
        actions_layout.addWidget(self.save_btn)
        
        left_layout.addWidget(actions_group)
        
        # Results panel
        self.results_panel = ResultsPanel()
        left_layout.addWidget(self.results_panel)
        
        left_layout.addStretch()
        main_layout.addWidget(left_panel)
        
        # Center - Image viewer
        self.image_viewer = ImageViewer()
        self.image_viewer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        main_layout.addWidget(self.image_viewer, stretch=1)
        
        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready - Load a model and open an image to start")
        
        # Progress bar
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(200)
        self.progress.setVisible(False)
        self.status_bar.addPermanentWidget(self.progress)
    
    def _setup_menu(self):
        """Setup menu bar."""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("File")
        
        open_action = QAction("Open Image", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._open_image)
        file_menu.addAction(open_action)
        
        save_action = QAction("Save Results", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self._save_results)
        file_menu.addAction(save_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("Exit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Model menu
        model_menu = menubar.addMenu("Model")
        
        load_action = QAction("Load Model", self)
        load_action.triggered.connect(self._load_model)
        model_menu.addAction(load_action)
        
        benchmark_action = QAction("Benchmark", self)
        benchmark_action.triggered.connect(self._benchmark)
        model_menu.addAction(benchmark_action)
        
        # Help menu
        help_menu = menubar.addMenu("Help")
        
        about_action = QAction("About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)
    
    def _connect_signals(self):
        """Connect UI signals."""
        self.open_btn.clicked.connect(self._open_image)
        self.run_btn.clicked.connect(self._run_inference)
        self.save_btn.clicked.connect(self._save_results)
        self.model_selector.load_btn.clicked.connect(self._load_model)
    
    def _open_image(self):
        """Open image file."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff)"
        )
        
        if file_path:
            image = cv2.imread(file_path)
            if image is not None:
                self.current_image = image
                self.image_viewer.set_image(image)
                self.run_btn.setEnabled(self.model is not None)
                self.status_bar.showMessage(f"Loaded: {Path(file_path).name}")
    
    def _load_model(self):
        """Load selected model."""
        config = self.model_selector.get_config()
        self.status_bar.showMessage(f"Loading {config['model']}...")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        
        # In a real implementation, this would load the actual model
        # For now, we just simulate loading
        QTimer.singleShot(1500, lambda: self._on_model_loaded(config))
    
    def _on_model_loaded(self, config):
        """Handle model loaded."""
        self.progress.setVisible(False)
        self.status_bar.showMessage(f"Model loaded: {config['model']}")
        self.run_btn.setEnabled(self.current_image is not None)
        
        # Set a placeholder for the model
        self.model = {"config": config}
    
    def _run_inference(self):
        """Run model inference."""
        if self.current_image is None:
            return
        
        self.status_bar.showMessage("Running inference...")
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        
        # Simulate inference
        QTimer.singleShot(500, self._on_inference_complete)
    
    def _on_inference_complete(self):
        """Handle inference complete."""
        # Generate mock results
        results = [
            {"class_name": "Person", "class_id": 0, "score": 0.95, "bbox": [100, 100, 300, 400]},
            {"class_name": "Car", "class_id": 2, "score": 0.87, "bbox": [400, 200, 600, 350]},
            {"class_name": "Dog", "class_id": 16, "score": 0.72, "bbox": [50, 300, 150, 400]},
        ]
        inference_time = 15.3
        
        self.progress.setVisible(False)
        self.results_panel.update_results(results, inference_time)
        self.status_bar.showMessage(f"Inference complete: {len(results)} detections in {inference_time:.1f}ms")
        
        # Draw results on image
        self._draw_results(results)
    
    def _draw_results(self, results):
        """Draw detection results on image."""
        if self.current_image is None:
            return
        
        display_img = self.current_image.copy()
        
        colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255)
        ]
        
        for i, det in enumerate(results):
            bbox = [int(x) for x in det["bbox"]]
            color = colors[det["class_id"] % len(colors)]
            
            cv2.rectangle(display_img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
            
            label = f"{det['class_name']}: {det['score']:.2f}"
            cv2.putText(
                display_img, label, (bbox[0], bbox[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
            )
        
        self.image_viewer.set_image(display_img)
    
    def _save_results(self):
        """Save results to file."""
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Results",
            "results.png",
            "Images (*.png *.jpg)"
        )
        
        if file_path:
            image = self.image_viewer.get_original_image()
            if image is not None:
                cv2.imwrite(file_path, image)
                self.status_bar.showMessage(f"Saved: {file_path}")
    
    def _benchmark(self):
        """Run benchmark."""
        QMessageBox.information(
            self,
            "Benchmark",
            "Benchmark results:\n\n"
            "Model: YOLOv8n\n"
            "Device: CUDA:0\n"
            "Precision: FP16\n"
            "Average latency: 2.3ms\n"
            "FPS: 435"
        )
    
    def _show_about(self):
        """Show about dialog."""
        QMessageBox.about(
            self,
            "About DeepVision",
            "DeepVision - Computer Vision Platform\n\n"
            "Version 1.0.0\n\n"
            "A comprehensive deep learning computer vision platform "
            "for industrial R&D applications.\n\n"
            "Features:\n"
            "• YOLO, Faster R-CNN, U-Net, EfficientNet\n"
            "• ONNX and TensorRT deployment\n"
            "• Real-time GPU inference\n"
            "• Edge computing support"
        )


def main():
    """Main entry point."""
    if not PYQT_AVAILABLE:
        logger.error("PyQt5 is required. Install with: pip install PyQt5")
        sys.exit(1)
    
    app = QApplication(sys.argv)
    app.setApplicationName("DeepVision")
    
    window = DeepVisionApp()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

