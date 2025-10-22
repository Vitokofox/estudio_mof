#!/usr/bin/env python3
"""
Test de conexión RTSP para la cámara Hikvision
"""
import cv2
import time

def test_rtsp_connection():
    # Configuración de la cámara
    host = "192.168.1.65"
    username = "admin"
    password = "Vision2025"
    channel = 101
    
    # URL RTSP
    rtsp_url = f"rtsp://{username}:{password}@{host}:554/Streaming/Channels/{channel}"
    
    print(f"Probando conexión RTSP a: {rtsp_url}")
    print("(La contraseña se muestra censurada para seguridad)")
    rtsp_url_display = f"rtsp://{username}:***@{host}:554/Streaming/Channels/{channel}"
    print(f"URL para mostrar: {rtsp_url_display}")
    
    # Intentar conexión
    print("\nIntentando conectar...")
    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    
    if not cap.isOpened():
        print("❌ ERROR: No se pudo abrir la conexión RTSP")
        return False
    
    print("✅ Conexión RTSP establecida exitosamente")
    
    # Intentar leer un frame
    print("Intentando leer frames...")
    for i in range(5):
        ret, frame = cap.read()
        if ret:
            h, w = frame.shape[:2]
            print(f"✅ Frame {i+1} leído exitosamente: {w}x{h} pixels")
        else:
            print(f"❌ No se pudo leer el frame {i+1}")
            break
        time.sleep(0.5)
    
    cap.release()
    print("\n✅ Prueba completada")
    return True

if __name__ == "__main__":
    test_rtsp_connection()