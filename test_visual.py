#!/usr/bin/env python3
"""
Prueba visual de la cámara - muestra la imagen en una ventana
"""
import cv2
from camera.capture import CameraConfig, HikvisionCapture
import time

def test_visual_camera():
    # Configuración
    cfg = CameraConfig(
        host="192.168.1.65",
        username="admin", 
        password="Vision2025",
        channel=101
    )
    
    print("Iniciando captura visual de cámara...")
    print("Presiona 'q' para salir")
    
    capture = HikvisionCapture(cfg)
    capture.start()
    
    cv2.namedWindow('Camara Hikvision', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Camara Hikvision', 800, 600)
    
    try:
        for frame, timestamp in capture.frames():
            if frame is not None:
                # Redimensionar para mejor visualización
                height, width = frame.shape[:2]
                if width > 1280:
                    scale = 1280 / width
                    new_width = int(width * scale)
                    new_height = int(height * scale)
                    frame = cv2.resize(frame, (new_width, new_height))
                
                cv2.imshow('Camara Hikvision', frame)
                
                # Salir con 'q'
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
            else:
                print("Frame perdido")
                
    except Exception as e:
        print(f"Error: {e}")
    finally:
        capture.stop()
        cv2.destroyAllWindows()
        print("Captura finalizada")

if __name__ == "__main__":
    test_visual_camera()