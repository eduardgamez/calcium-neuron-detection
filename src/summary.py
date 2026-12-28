"""Imágenes resumen: condensan el vídeo (T, alto, ancho) en una sola imagen."""

import numpy as np
import cv2

def mean_image(video):
    """Brillo medio de cada píxel a lo largo del tiempo."""
    return video.mean(axis=0, dtype=np.float32)


def max_image(video):
    """Brillo máximo de cada píxel a lo largo del tiempo."""
    return video.max(axis=0).astype(np.float32)

# Estandariza la serie temporal de cada píxel: resta su media y divide entre su desviación típica.
# En cada fotograma, multiplica cada píxel por la suma de sus 8 vecinos (boxFilter 3x3 menos el propio píxel).
# Acumulado en el tiempo y dividido entre fotogramas y número de vecinos, da la correlación media con sus vecinos.
def correlation_image(video):
    """Correlación media de cada píxel con sus 8 vecinos a lo largo del tiempo."""
    # Así evitamos que np.std cree una copia de todo el vídeo en memoria.
    mean = mean_image(video)
    suma = np.zeros_like(mean)
    for frame in video:
        suma += (frame - mean) ** 2
    std = np.sqrt(suma / len(video)) + 1e-6
    corr = np.zeros_like(mean)
    for frame in video:
        z = (frame - mean) / std
        vecinos = cv2.boxFilter(z, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) - z
        corr += z * vecinos
    n = cv2.boxFilter(np.ones_like(mean), -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT) - 1
    return corr / (len(video) * n)
