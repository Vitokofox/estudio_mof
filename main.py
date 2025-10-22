# MOF Viewer – PySide6 UI (con captura Hikvision)
# Autor: Victor + ChatGPT
# Integra captura RTSP Hikvision (io/capture.py) al canvas En vivo.
# Requiere: pip install opencv-python PySide6
# y el módulo io/capture.py creado previamente.

from __future__ import annotations
import sys, threading, os, time
from datetime import datetime
from dataclasses import dataclass
from typing import Optional

from PySide6.QtCore import Qt, QTimer, QRect, QSize, Signal, QObject
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QImage
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QLabel,
    QPushButton, QStackedWidget, QFrame, QFormLayout, QComboBox,
    QDoubleSpinBox, QGroupBox, QMessageBox, QStatusBar
)
from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis

import cv2
import numpy as np

# ---- módulo cámara (del directorio camera/capture.py) ----
try:
    from camera.capture import CameraConfig, HikvisionCapture
except Exception:
    CameraConfig = None
    HikvisionCapture = None

# ============================
# Tema/estilos
# ============================
@dataclass
class Theme:
    primary: str = "#0a5c3c"
    primary_dark: str = "#084d33"
    primary_light: str = "#1f7a54"
    accent: str = "#5fbf88"
    bg: str = "#0e1111"
    surface: str = "#171a1a"
    text: str = "#e6f0ea"
    text_muted: str = "#a6b5ad"

THEME = Theme()

APP_QSS = f"""
* {{ color: {THEME.text}; font-family: 'Inter', 'Segoe UI', Roboto, Arial; }}
QMainWindow {{ background: {THEME.bg}; }}
QFrame#SideBar {{ background: {THEME.surface}; border-right: 1px solid #262a2a; }}
QPushButton.nav {{ background: transparent; border: none; text-align: left; padding: 10px 12px; border-radius: 8px; color: {THEME.text_muted}; }}
QPushButton.nav:hover {{ background: rgba(95,191,136,0.15); color: {THEME.text}; }}
QPushButton.nav[current="true"] {{ background: {THEME.primary_dark}; color: white; }}
QLabel.badge {{ background: {THEME.primary_light}; color: white; padding: 4px 8px; border-radius: 999px; font-weight: 600; }}
QGroupBox {{ border: 1px solid #2a2f2f; border-radius: 10px; margin-top: 12px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 2px 6px; color: {THEME.text_muted}; }}
QDoubleSpinBox, QComboBox {{ background: #101414; border: 1px solid #2a2f2f; border-radius: 8px; padding: 6px 8px; }}
QPushButton.cta {{ background: {THEME.primary}; border: none; padding: 10px 14px; border-radius: 10px; font-weight: 600; }}
QPushButton.cta:hover {{ background: {THEME.primary_light}; }}
QPushButton.ghost {{ background: transparent; border: 1px solid #2a2f2f; padding: 9px 14px; border-radius: 10px; color: {THEME.text_muted}; }}
QPushButton.ghost:hover {{ border-color: {THEME.accent}; color: {THEME.text}; }}
"""

# ============================
# Utilidades de video
# ============================

def cv_to_qpixmap(frame: np.ndarray) -> QPixmap:
    if frame is None:
        return QPixmap()
    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    qimg = QImage(rgb.data, w, h, 3*w, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg)


class CaptureWorker(QObject):
    frameReady = Signal(QPixmap, float)
    started = Signal()
    stopped = Signal()
    error = Signal(str)
    recordingStarted = Signal(str)  # Emite el nombre del archivo
    recordingStopped = Signal()

    def __init__(self, cfg: 'CameraConfig'):
        super().__init__()
        self.cfg = cfg
        self._cap = None
        self._run = False
        self._thread = None
        # Variables para grabación
        self._recording = False
        self._video_writer = None
        self._output_filename = None

    def start(self):
        if HikvisionCapture is None:
            self.error.emit("io/capture.py no disponible")
            return
        if self._run:
            return
        self._run = True
        self._cap = HikvisionCapture(self.cfg)
        self._cap.start()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        self.started.emit()

    def _loop(self):
        try:
            for frame, ts in self._cap.frames():
                if not self._run:
                    break
                
                # Grabar frame si está grabando
                if self._recording:
                    self._ensure_video_writer(frame)
                    if self._video_writer is not None:
                        self._video_writer.write(frame)
                
                self.frameReady.emit(cv_to_qpixmap(frame), ts)
        except Exception as e:
            self.error.emit(str(e))
        finally:
            self.stop()

    def stop(self):
        if not self._run:
            return
        self._run = False
        # Detener grabación si está activa
        self.stop_recording()
        try:
            if self._cap:
                self._cap.stop()
        finally:
            self._cap = None
            self.stopped.emit()

    def start_recording(self):
        """Inicia la grabación de video"""
        if self._recording or not self._run:
            return False
        
        # Crear directorio de videos si no existe
        videos_dir = "videos"
        if not os.path.exists(videos_dir):
            os.makedirs(videos_dir)
        
        # Generar nombre de archivo con timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._output_filename = os.path.join(videos_dir, f"MOF_recording_{timestamp}.mp4")
        
        # Configurar VideoWriter (se inicializa cuando llegue el primer frame)
        self._recording = True
        self.recordingStarted.emit(self._output_filename)
        return True
    
    def stop_recording(self):
        """Detiene la grabación de video"""
        if not self._recording:
            return
            
        self._recording = False
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None
        
        self.recordingStopped.emit()
    
    def _ensure_video_writer(self, frame):
        """Inicializa el VideoWriter con las dimensiones del primer frame"""
        if self._video_writer is None and self._recording:
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self._video_writer = cv2.VideoWriter(
                self._output_filename, 
                fourcc, 
                20.0,  # FPS
                (w, h)
            )


# ============================
# Widgets base
# ============================
class Header(QWidget):
    startClicked = Signal()
    freezeClicked = Signal()
    measureClicked = Signal()
    recordClicked = Signal()

    def __init__(self):
        super().__init__()
        lay = QHBoxLayout(self); lay.setContentsMargins(16,12,16,12); lay.setSpacing(12)
        title = QLabel("MOF Viewer · CT1"); title.setStyleSheet("font-size:20px; font-weight:700;")
        self.badge_producto = QLabel("Producto: -"); self.badge_producto.setObjectName("badge")
        self.badge_producto.setStyleSheet("QLabel#badge { background:#284f3f; color:#d4f1e4; padding:4px 10px; border-radius:999px; font-weight:600; }")
        lay.addWidget(title); lay.addSpacing(12); lay.addWidget(self.badge_producto); lay.addStretch()
        self.kpi_rend = QLabel("Rend.: — %"); self.kpi_rend.setStyleSheet("font-size:16px; color:#bfe8d0;"); lay.addWidget(self.kpi_rend)
        self.btn_start = QPushButton("Iniciar"); self.btn_start.setProperty("class","cta")
        self.btn_freeze = QPushButton("Congelar"); self.btn_freeze.setProperty("class","ghost")
        self.btn_measure = QPushButton("Medir"); self.btn_measure.setProperty("class","cta")
        self.btn_record = QPushButton("● Grabar"); self.btn_record.setProperty("class","cta")
        for b in (self.btn_start, self.btn_freeze, self.btn_measure, self.btn_record): b.setCursor(Qt.PointingHandCursor)
        self.btn_start.clicked.connect(self.startClicked)
        self.btn_freeze.clicked.connect(self.freezeClicked)
        self.btn_measure.clicked.connect(self.measureClicked)
        self.btn_record.clicked.connect(self.recordClicked)
        lay.addSpacing(8); lay.addWidget(self.btn_start); lay.addWidget(self.btn_freeze); lay.addWidget(self.btn_measure); lay.addWidget(self.btn_record)

    def set_producto(self, name: str):
        self.badge_producto.setText(f"Producto: {name}")

    def set_rendimiento(self, value: Optional[float]):
        self.kpi_rend.setText("Rend.: — %" if value is None else f"Rend.: {value:.1f} %")
    
    def set_recording(self, recording: bool):
        if recording:
            self.btn_record.setText("⏹ Detener")
            self.btn_record.setStyleSheet("QPushButton { background-color: #dc3545; }")
        else:
            self.btn_record.setText("● Grabar")
            self.btn_record.setStyleSheet("")


class SideBar(QFrame):
    pageChanged = Signal(int)
    def __init__(self):
        super().__init__(); self.setObjectName("SideBar")
        lay = QVBoxLayout(self); lay.setContentsMargins(10,14,10,14); lay.setSpacing(8)
        logo = QLabel("ARAUCO · MOF"); logo.setStyleSheet("font-size:18px; font-weight:800; color:#e6f0ea;"); lay.addWidget(logo)
        self.btns = []
        for i, text in enumerate(["En vivo","Medición","Calibración","Datos","Configuración"]):
            b = QPushButton(text); b.setProperty("class","nav"); b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=None, idx=i: self.set_current(idx))
            lay.addWidget(b); self.btns.append(b)
        lay.addStretch(); self.set_current(0)
    def set_current(self, idx: int):
        for i,b in enumerate(self.btns):
            b.setProperty("current","true" if i==idx else "false"); b.style().unpolish(b); b.style().polish(b)
        self.pageChanged.emit(idx)


class VideoCanvas(QLabel):
    rectChanged = Signal(QRect)
    def __init__(self):
        super().__init__(); self.setMinimumSize(800,460); self.setFrameShape(QFrame.StyledPanel)
        self.setStyleSheet("background:#0b0e0e; border:1px solid #232828; border-radius:12px;")
        self._pix: Optional[QPixmap] = None; self._dragging=False; self._rect=QRect(); self._frozen=False
    def setFrame(self, pix: QPixmap):
        if not self._frozen:
            self._pix = pix; self.update()
    def freeze(self, on: bool):
        self._frozen = on
    def currentRect(self) -> QRect:
        return QRect(self._rect)
    def paintEvent(self, e):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing, True)
        if self._pix:
            scaled = self._pix.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            x = (self.width()-scaled.width())//2; y=(self.height()-scaled.height())//2
            p.drawPixmap(x,y,scaled)
        else:
            p.fillRect(self.rect(), QColor("#0b0e0e")); pen = QPen(QColor("#223")); pen.setStyle(Qt.DashLine); p.setPen(pen)
            p.drawText(self.rect(), Qt.AlignCenter, "Video en vivo (sin señal)")
        if not self._rect.isNull():
            pen = QPen(QColor("#5fbf88")); pen.setWidth(2); p.setPen(pen); p.drawRoundedRect(self._rect,6,6)
    def mousePressEvent(self, ev):
        if ev.button()==Qt.LeftButton: self._dragging=True; self._rect=QRect(ev.pos(), QSize(1,1)); self.update()
    def mouseMoveEvent(self, ev):
        if self._dragging: self._rect.setBottomRight(ev.pos()); self.rectChanged.emit(self._rect); self.update()
    def mouseReleaseEvent(self, ev):
        if ev.button()==Qt.LeftButton and self._dragging:
            self._dragging=False; self._rect=self._rect.normalized(); self.rectChanged.emit(self._rect); self.update()


class LivePage(QWidget):
    def __init__(self):
        super().__init__()
        lay = QVBoxLayout(self); lay.setContentsMargins(10,10,10,10); lay.setSpacing(10)
        self.canvas = VideoCanvas(); lay.addWidget(self.canvas)
        row = QHBoxLayout(); self.lbl_rect = QLabel("Rect: —"); self.lbl_pxmm = QLabel("px/mm: x— y—")
        row.addWidget(self.lbl_rect); row.addStretch(); row.addWidget(self.lbl_pxmm); lay.addLayout(row)
        self._frozen=False; self.canvas.rectChanged.connect(self._on_rect)
    def _on_rect(self, r: QRect):
        self.lbl_rect.setText(f"Rect: {r.width()}×{r.height()} px @ ({r.x()},{r.y()})")
    def toggle_freeze(self):
        self._frozen= not self._frozen; self.canvas.freeze(self._frozen)
    def measure(self):
        QMessageBox.information(self, "Medir", "Medición se conectará al módulo de análisis.")


class CalibracionPage(QWidget):
    calibrationChanged = Signal(float, float)
    def __init__(self):
        super().__init__(); lay = QVBoxLayout(self); lay.setContentsMargins(12,12,12,12); lay.setSpacing(10)
        info = QLabel("Calibración px/mm: establece valores X/Y."); info.setStyleSheet("color:#a6b5ad"); lay.addWidget(info)
        form = QFormLayout(); form.setLabelAlignment(Qt.AlignRight)
        self.sp_x = QDoubleSpinBox(); self.sp_x.setRange(0.01,1000.0); self.sp_x.setValue(3.00)
        self.sp_y = QDoubleSpinBox(); self.sp_y.setRange(0.01,1000.0); self.sp_y.setValue(3.00)
        form.addRow("px/mm (X)", self.sp_x); form.addRow("px/mm (Y)", self.sp_y)
        box = QGroupBox("Acciones"); v = QVBoxLayout(box)
        self.btn_apply = QPushButton("Guardar calibración"); self.btn_apply.setProperty("class","cta"); v.addWidget(self.btn_apply)
        lay.addLayout(form); lay.addWidget(box); lay.addStretch()
        self.btn_apply.clicked.connect(self._apply)
    def _apply(self):
        self.calibrationChanged.emit(self.sp_x.value(), self.sp_y.value())
        QMessageBox.information(self, "Calibración", "Guardada (persistencia pendiente)")


class DatosPage(QWidget):
    def __init__(self):
        super().__init__(); lay = QVBoxLayout(self); lay.setContentsMargins(12,12,12,12); lay.setSpacing(10)
        self.series = QLineSeries(); self.series.setName("% Rendimiento"); self.series.append(0,52.0); self.series.append(1,49.5); self.series.append(2,53.0)
        chart = QChart(); chart.addSeries(self.series); chart.setTitle("Tendencia de rendimiento (demo)"); chart.legend().setVisible(True)
        ax_x = QValueAxis(); ax_x.setTitleText("Muestras"); ax_y = QValueAxis(); ax_y.setTitleText("% "); ax_y.setRange(0,100)
        chart.addAxis(ax_x, Qt.AlignBottom); chart.addAxis(ax_y, Qt.AlignLeft); self.series.attachAxis(ax_x); self.series.attachAxis(ax_y)
        view = QChartView(chart); view.setRenderHint(QPainter.Antialiasing); view.setStyleSheet("background:#0e1111;")
        lay.addWidget(view); hint = QLabel("* Gráfico se alimentará desde DB."); hint.setStyleSheet("color:#a6b5ad"); lay.addWidget(hint); lay.addStretch()


class ConfigPage(QWidget):
    productoChanged = Signal(str)
    def __init__(self):
        super().__init__(); lay = QVBoxLayout(self); lay.setContentsMargins(12,12,12,12); lay.setSpacing(10)
        frm = QFormLayout(); frm.setLabelAlignment(Qt.AlignRight)
        self.cmb_prod = QComboBox(); self.cmb_prod.addItems(["China","Doméstico","Finger","Otros"])
        self.sp_esp = QDoubleSpinBox(); self.sp_esp.setSuffix(" mm"); self.sp_esp.setRange(1,400); self.sp_esp.setValue(38)
        self.sp_an  = QDoubleSpinBox(); self.sp_an.setSuffix(" mm"); self.sp_an.setRange(1,600); self.sp_an.setValue(147)
        self.sp_obj = QDoubleSpinBox(); self.sp_obj.setSuffix(" %"); self.sp_obj.setRange(0,100); self.sp_obj.setValue(51)
        frm.addRow("Producto:", self.cmb_prod); frm.addRow("Espesor:", self.sp_esp); frm.addRow("Ancho:", self.sp_an); frm.addRow("Objetivo rendimiento:", self.sp_obj)
        box = QGroupBox("Acciones"); v = QVBoxLayout(box)
        self.btn_save = QPushButton("Guardar parámetros"); self.btn_save.setProperty("class","cta"); v.addWidget(self.btn_save)
        lay.addLayout(frm); lay.addWidget(box); lay.addStretch(); self.btn_save.clicked.connect(self._save)
    def _save(self):
        self.productoChanged.emit(self.cmb_prod.currentText()); QMessageBox.information(self, "Configuración", "Parámetros guardados (en memoria)")


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__(); self.setWindowTitle("MOF Viewer · Arauco"); self.resize(1200,720)
        self.status = QStatusBar(); self.setStatusBar(self.status); self.status.showMessage("Listo")
        root = QWidget(); self.setCentralWidget(root); h = QHBoxLayout(root); h.setContentsMargins(0,0,0,0); h.setSpacing(0)
        self.sidebar = SideBar(); h.addWidget(self.sidebar, 0)
        content = QWidget(); content_lay = QVBoxLayout(content); content_lay.setContentsMargins(0,0,0,0); content_lay.setSpacing(0)
        self.header = Header(); content_lay.addWidget(self.header, 0)
        self.stack = QStackedWidget(); self.page_live = LivePage(); self.page_med = QWidget(); self.page_med.setLayout(QVBoxLayout()); self.page_med.layout().addWidget(QLabel("Página Medición (en construcción)"))
        self.page_cal = CalibracionPage(); self.page_dat = DatosPage(); self.page_cfg = ConfigPage()
        for w in (self.page_live, self.page_med, self.page_cal, self.page_dat, self.page_cfg): self.stack.addWidget(w)
        content_lay.addWidget(self.stack, 1); h.addWidget(content, 1)
        # Conexiones generales
        self.sidebar.pageChanged.connect(self.stack.setCurrentIndex)
        self.header.freezeClicked.connect(self.page_live.toggle_freeze)
        self.header.measureClicked.connect(self.page_live.measure)
        self.page_cfg.productoChanged.connect(self.header.set_producto)
        self.page_cal.calibrationChanged.connect(self._on_calibration)
        # Captura de cámara
        self.cap_worker: Optional[CaptureWorker] = None
        self._recording = False  # Estado de grabación
        if CameraConfig is not None:
            cfg = CameraConfig(host="192.168.1.65", username="admin", password="Vision2025", channel=101)
            self.cap_worker = CaptureWorker(cfg)
            self.cap_worker.frameReady.connect(lambda pix, ts: self.page_live.canvas.setFrame(pix))
            self.cap_worker.error.connect(lambda msg: self.status.showMessage(f"Error cámara: {msg}"))
            self.cap_worker.started.connect(lambda: self.status.showMessage("Cámara: capturando..."))
            self.cap_worker.stopped.connect(lambda: self.status.showMessage("Cámara detenida"))
            self.cap_worker.recordingStarted.connect(self._on_recording_started)
            self.cap_worker.recordingStopped.connect(self._on_recording_stopped)
            self.header.startClicked.connect(self.cap_worker.start)
            self.header.recordClicked.connect(self._toggle_recording)
        else:
            self.header.startClicked.connect(lambda: QMessageBox.warning(self, "Cámara", "camera/capture.py no disponible"))
            self.header.recordClicked.connect(lambda: QMessageBox.warning(self, "Grabación", "camera/capture.py no disponible"))
        self.setStyleSheet(APP_QSS)
    def _on_calibration(self, px_x: float, px_y: float):
        self.status.showMessage(f"Calibración px/mm -> X:{px_x:.3f}  Y:{px_y:.3f}", 5000)
    
    def _toggle_recording(self):
        """Alterna entre iniciar y detener grabación"""
        if not self.cap_worker:
            return
            
        if not self._recording:
            if self.cap_worker.start_recording():
                self._recording = True
            else:
                QMessageBox.warning(self, "Grabación", "No se pudo iniciar la grabación. Asegúrate de que la cámara esté funcionando.")
        else:
            self.cap_worker.stop_recording()
            self._recording = False
    
    def _on_recording_started(self, filename: str):
        """Callback cuando inicia la grabación"""
        self._recording = True
        self.header.set_recording(True)
        self.status.showMessage(f"📹 Grabando video: {filename}")
    
    def _on_recording_stopped(self):
        """Callback cuando se detiene la grabación"""
        self._recording = False
        self.header.set_recording(False)
        self.status.showMessage("⏹ Grabación detenida")
    def closeEvent(self, e):
        try:
            if self.cap_worker: self.cap_worker.stop()
        finally:
            super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    win = MainWindow(); win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

