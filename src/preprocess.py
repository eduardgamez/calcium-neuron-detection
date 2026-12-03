"""Preprocesado del vídeo: detectar fotogramas defectuosos, filtrar ruido y corregir el fondo."""

import numpy as np
import cv2

def frame_quality(video):
    """Dos medidas por fotograma: su brillo medio y cuánto se parece a la imagen media del vídeo."""
    brillo = video.mean(axis=(1, 2))

    ref = np.median(video, axis=0).ravel()
    ref = (ref - ref.mean()) / ref.std()
    parecido = np.empty(len(video))
    for t, frame in enumerate(video):
        f = frame.ravel()
        parecido[t] = np.mean((f - f.mean()) / f.std() * ref)
    return brillo, parecido

def bad_frames(brillo, parecido, k=5, margen=10):
    """Marca los fotogramas anormalmente oscuros o distintos al resto del vídeo, más un margen alrededor."""
    def muy_bajo(x):
        mediana = np.median(x)
        dispersion = 1.4826 * np.median(np.abs(x - mediana))
        return x < mediana - k * dispersion

    malos = muy_bajo(brillo) | muy_bajo(parecido)
    for t in np.flatnonzero(malos):
        malos[max(0, t - margen):t + margen + 1] = True
    return malos

def denoise(img, sigma=1):
    """Suaviza la imagen con un filtro gaussiano para reducir el ruido granulado."""
    return cv2.GaussianBlur(img, (0, 0), sigma)
    # El filtro gaussiano es la sustitución de cada píxel por una media ponderada de sus vecinos según cercanía.

def estimate_background(img, radio=8):
    """Estima el fondo con una apertura: borra todo lo brillante más pequeño que el disco."""
    disco = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radio + 1, 2 * radio + 1))
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, disco)

