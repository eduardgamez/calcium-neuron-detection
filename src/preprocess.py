"""Preprocesado de las imágenes resumen: filtrar ruido y corregir el fondo."""

import cv2

def denoise(img, sigma=1):
    """Suaviza la imagen con un filtro gaussiano para reducir el ruido granulado."""
    return cv2.GaussianBlur(img, (0, 0), sigma)
    # El filtro gaussiano es la sustitución de cada píxel por una media ponderada de sus vecinos según cercanía.

def estimate_background(img, radio=8):
    """Estima el fondo con una apertura: borra todo lo brillante más pequeño que el disco."""
    disco = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radio + 1, 2 * radio + 1))
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, disco)

def top_hat(img):
    """Imagen sin grano ni fondo: la suavizada menos su fondo."""
    suave = denoise(img)
    return suave - estimate_background(suave)
