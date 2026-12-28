"""Preprocesado de las imágenes resumen: filtrar ruido y corregir el fondo."""

import cv2
import numpy as np

def reescalar(img, factor):
    """Cambia el tamaño de una imagen resumen: factor 2 duplica el alto y el ancho."""
    return cv2.resize(img, None, fx=factor, fy=factor, interpolation=cv2.INTER_LINEAR)

def a_tamano_original(mapa, forma):
    """Devuelve un mapa de regiones o una máscara al tamaño del vídeo. Cada píxel toma el valor del más cercano, sin mezclar etiquetas."""
    filas, columnas = [((np.arange(n) + 0.5) * m / n).astype(int) for n, m in zip(forma, mapa.shape)]
    return mapa[np.ix_(filas, columnas)]

def normalizar(img):
    """Expresa cada píxel en desviaciones robustas (MAD) sobre el fondo, para poder comparar vídeos con distinto brillo o ruido."""
    mediana = np.median(img)
    return (img - mediana) / (1.4826 * np.median(np.abs(img - mediana)))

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
