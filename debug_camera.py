#!/usr/bin/env python3
"""
Debug del MOF Viewer - versión simplificada para probar la cámara
"""
import sys
from PySide6.QtWidgets import QApplication, QMainWindow, QVBoxLayout, QWidget, QLabel, QPushButton
from PySide6.QtCore import QTimer, QObject, Signal
from PySide6.QtGui import QPixmap, QImage
import cv2
import numpy as np
import threading

from camera.capture import CameraConfig, HikvisionCapture

def cv_to_qpixmap(frame):
    if frame is None:
        print("Frame es None")
        return QPixmap()
    
    print(f"Frame shape: {frame.shape}, dtype: {frame.dtype}")
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    qimg = QImage(rgb.data, w, h, 3*w, QImage.Format_RGB888)
    pixmap = QPixmap.fromImage(qimg)
    print(f"Pixmap creado: {pixmap.width()}x{pixmap.height()}")
    return pixmap

class CameraWidget(QLabel):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(800, 600)
        self.setStyleSheet("border: 1px solid gray; background: black;")
        self.setText("Esperando frames de cámara...")
        self.setWordWrap(True)
        
    def setFrame(self, pixmap):
        print(f"Recibiendo pixmap: {pixmap.width()}x{pixmap.height()}")
        if not pixmap.isNull():
            scaled = pixmap.scaled(self.size(), 1, 1)  # Qt.KeepAspectRatio, Qt.SmoothTransformation
            self.setPixmap(scaled)
        else:
            self.setText("Pixmap vacío recibido")

class CameraWorker(QObject):
    frameReady = Signal(QPixmap)
    
    def __init__(self):
        super().__init__()
        self.running = False
        self.capture = None
        
    def start_capture(self):
        if self.running:
            return
            
        print("Iniciando worker de cámara...")
        cfg = CameraConfig(
            host="192.168.1.65",
            username="admin", 
            password="Vision2025",
            channel=101
        )
        
        self.capture = HikvisionCapture(cfg)
        self.capture.start()
        self.running = True
        
        # Iniciar thread para leer frames
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        print("Worker iniciado")
        
    def _capture_loop(self):
        frame_count = 0
        try:
            for frame, timestamp in self.capture.frames():
                if not self.running:
                    break
                    
                frame_count += 1
                if frame_count % 30 == 0:  # Log cada 30 frames
                    print(f"Frame {frame_count} procesado")
                
                pixmap = cv_to_qpixmap(frame)
                self.frameReady.emit(pixmap)
                
        except Exception as e:
            print(f"Error en capture loop: {e}")
        finally:
            print("Capture loop terminado")
            
    def stop_capture(self):
        self.running = False
        if self.capture:
            self.capture.stop()

class DebugWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Debug MOF Camera")
        self.setGeometry(100, 100, 1000, 700)
        
        # Widget central
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        
        # Botón start
        self.btn_start = QPushButton("Iniciar Cámara")
        self.btn_start.clicked.connect(self.start_camera)
        layout.addWidget(self.btn_start)
        
        # Widget de cámara
        self.camera_widget = CameraWidget()
        layout.addWidget(self.camera_widget)
        
        # Status
        self.status_label = QLabel("Listo para iniciar")
        layout.addWidget(self.status_label)
        
        # Worker
        self.worker = CameraWorker()
        self.worker.frameReady.connect(self.camera_widget.setFrame)
        
    def start_camera(self):
        self.status_label.setText("Iniciando cámara...")
        self.btn_start.setEnabled(False)
        self.worker.start_capture()
        self.status_label.setText("Cámara iniciada - debería mostrar video")

def main():
    app = QApplication(sys.argv)
    window = DebugWindow()
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()