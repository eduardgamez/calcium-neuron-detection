"""Segmentación: de una imagen preprocesada a regiones candidatas."""

import numpy as np
from scipy import ndimage

from skimage.feature import peak_local_max
from skimage.morphology import opening, closing, remove_small_holes, disk

def binarize(img, k=3, radio=1, hueco_max=30):
    """Máscara de candidatas: umbral sobre el ruido de fondo, quitar motas, cerrar bordes rotos y rellenar agujeros pequeños."""
    mediana = np.median(img)
    dispersion = 1.4826 * np.median(np.abs(img - mediana))
    mask = img > mediana + k * dispersion
    mask = opening(mask, disk(radio))
    mask = closing(mask, disk(radio))
    return remove_small_holes(mask, max_size=hueco_max)

def detectar(img, sigma=3, k=2):
    """Centros (fila, columna) de las manchas del tamaño de una neurona."""
    resp = -ndimage.gaussian_laplace(img, sigma)
    mediana = np.median(resp)
    dispersion = 1.4826 * np.median(np.abs(resp - mediana))
    return peak_local_max(resp, min_distance=4, threshold_abs=mediana + k * dispersion, exclude_border=5)
