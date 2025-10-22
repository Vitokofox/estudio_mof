"""
io/capture.py – Módulo de conexión a cámara Hikvision DS-2CD2043G2-I (2.8mm)
-----------------------------------------------------------------------------
Provee una clase de alto nivel para capturar frames en tiempo real desde RTSP
(con reconexión automática, baja latencia y cola de 1 frame). Compatible con
OpenCV (FFmpeg) y pensado para integrarse a la UI PySide6.

• Modelos Hikvision típicos usan estas rutas RTSP:
  - Main stream (canal 1):  /Streaming/Channels/101
  - Sub stream  (canal 1):  /Streaming/Channels/102
  - (Para canal 2 sería 201/202, etc.)

• Ejemplos de URL:
  rtsp://user:pass@192.168.1.64:554/Streaming/Channels/101
  rtsp://user:pass@192.168.1.64:554/Streaming/Channels/102

• Sugerencias de cámara para baja latencia:
  - Codec H.264 (Baseline/Main), CBR, bitrate acorde, GOP/iframe=1–2×FPS.
  - Substream 640×360/704×576 @ 15–25 FPS para análisis rápido.
  - Desactivar WDR/3DNR agresivo si introduce retardo.

Uso rápido:

    from io.capture import HikvisionCapture, CameraConfig

    cfg = CameraConfig(host="192.168.1.64", username="admin", password="***", channel=101)
    cap = HikvisionCapture(cfg)
    cap.start()
    for frame, ts in cap.frames():
        # frame = numpy.ndarray (BGR)
        ...
    cap.stop()

Integración con PySide6: usar cap.set_callback(on_frame) para empujar frames
al hilo de UI con señales/slots (ver controller en ui/live_controller.py).
"""
from __future__ import annotations

import cv2
import time
import threading
from dataclasses import dataclass
from queue import Queue, Empty
from typing import Callable, Generator, Optional, Tuple


@dataclass
class CameraConfig:
    host: str = "192.168.1.65"
    username: str = "admin"
    password: str = "Vision2025"
    port: int = 554
    channel: int = 101  # 101 main, 102 sub (canal 1); 201/202 para canal 2
    transport: str = "tcp"  # "tcp" o "udp" (tcp recomendado para estabilidad)
    # Opciones de captura
    buffer_size: int = 2          # reduce latency en FFmpeg
    width: Optional[int] = None   # hint; la cámara determina resolución real
    height: Optional[int] = None
    fps_hint: Optional[int] = None
    reconnect_initial_sec: float = 1.5
    reconnect_max_sec: float = 10.0

    def rtsp_url(self) -> str:
        # Nota: Hikvision acepta ?transportmode=unicast&profile=Profile_1 en algunos firmwares.
        return (
            f"rtsp://{self.username}:{self.password}@{self.host}:{self.port}/"
            f"Streaming/Channels/{self.channel}"
        )


class HikvisionCapture:
    """Captura robusta con reconexión automática.

    - start()/stop() controlan el hilo lector.
    - frames() itera el último frame disponible (cola tamaño 1).
    - set_callback(cb) permite push por callback en cada frame.
    """

    def __init__(self, cfg: CameraConfig):
        self.cfg = cfg
        self._cap: Optional[cv2.VideoCapture] = None
        self._t: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._queue: Queue[Tuple[object, float]] = Queue(maxsize=1)
        self._callback: Optional[Callable[[object, float], None]] = None
        self._lock = threading.Lock()

    # ------------------------- API pública -------------------------
    def start(self) -> None:
        if self._t and self._t.is_alive():
            return
        self._stop.clear()
        self._t = threading.Thread(target=self._run, name="HikvisionCapture", daemon=True)
        self._t.start()

    def stop(self) -> None:
        self._stop.set()
        if self._t and self._t.is_alive():
            self._t.join(timeout=2.0)
        self._release_cap()

    def frames(self) -> Generator[Tuple[object, float], None, None]:
        """Generador que entrega (frame_bgr, timestamp_s)."""
        while not self._stop.is_set():
            try:
                item = self._queue.get(timeout=0.5)
            except Empty:
                continue
            yield item

    def set_callback(self, cb: Callable[[object, float], None]) -> None:
        self._callback = cb

    # ------------------------- Internals ---------------------------
    def _open_cap(self) -> bool:
        self._release_cap()
        url = self.cfg.rtsp_url()
        # Usar backend FFMPEG explícitamente si está disponible
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)

        # Hints de baja latencia (pueden no ser soportados por todos los builds)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, self.cfg.buffer_size)
        except Exception:
            pass
        if self.cfg.fps_hint:
            cap.set(cv2.CAP_PROP_FPS, float(self.cfg.fps_hint))
        if self.cfg.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.cfg.width))
        if self.cfg.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.cfg.height))

        ok, _ = cap.read()
        if not ok:
            cap.release()
            return False
        self._cap = cap
        return True

    def _release_cap(self) -> None:
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                finally:
                    self._cap = None

    def _run(self) -> None:
        backoff = self.cfg.reconnect_initial_sec
        while not self._stop.is_set():
            if self._cap is None and not self._open_cap():
                time.sleep(backoff)
                backoff = min(self.cfg.reconnect_max_sec, backoff * 1.6)
                continue

            # Si abrió, reset backoff
            backoff = self.cfg.reconnect_initial_sec

            # Lectura de frames
            ok, frame = self._cap.read() if self._cap else (False, None)
            if not ok or frame is None:
                # Forzar reintento: cerrar y reabrir con backoff
                self._release_cap()
                time.sleep(backoff)
                backoff = min(self.cfg.reconnect_max_sec, backoff * 1.6)
                continue

            ts = time.time()

            # Cola de 1: descartar anterior para minimizar latencia
            if self._queue.full():
                try:
                    self._queue.get_nowait()
                except Empty:
                    pass
            self._queue.put((frame, ts))

            # Callback directo si está configurado
            if self._callback is not None:
                try:
                    self._callback(frame, ts)
                except Exception:
                    # No interrumpir el hilo por errores de callback
                    pass

    # -------------------- Utilidades adicionales ------------------
    @staticmethod
    def build_channel(main: bool = True, cam_index: int = 1) -> int:
        """
        Retorna el número de canal RTSP Hikvision correcto.
        cam_index=1 -> 1xx; cam_index=2 -> 2xx, etc. main->x01, sub->x02
        """
        base = cam_index * 100
        return base + (1 if main else 2)

    @staticmethod
    def snapshot_url(host: str, channel: int = 101) -> str:
        """Devuelve la URL ISAPI de snapshot JPEG (si está habilitada en la cámara).
        Requiere autenticación HTTP básica con (username, password).
        Ejemplo ruta: http://host/ISAPI/Streaming/channels/101/picture
        """
        return f"http://{host}/ISAPI/Streaming/channels/{channel}/picture"

    @staticmethod
    def get_snapshot(host: str, username: str, password: str, channel: int = 101, timeout: float = 2.0):
        """Obtiene un snapshot JPEG como bytes usando requests (opcional).
        Devuelve None si falla o si requests no está instalado.
        """
        try:
            import requests  # opcional
        except Exception:
            return None
        url = HikvisionCapture.snapshot_url(host, channel)
        try:
            r = requests.get(url, auth=(username, password), timeout=timeout)
            if r.status_code == 200:
                return r.content
        except Exception:
            return None
        return None
