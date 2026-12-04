"""Segmentación: de una imagen preprocesada a regiones candidatas."""

import numpy as np
from scipy import ndimage

from skimage.feature import peak_local_max
from skimage.morphology import opening, closing, remove_small_holes, disk
from skimage.segmentation import watershed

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

def split_candidates(img, mask, picos, radio_max=8, radio_min=3, area_min=13):
    """Divide la máscara en una región por pico con watershed. Cada pico tiene al menos un disco de radio_min y no crece más allá de radio_max."""
    marcadores = np.zeros(mask.shape, dtype=np.int32)
    marcadores[picos[:, 0], picos[:, 1]] = np.arange(1, len(picos) + 1)
    distancia = ndimage.distance_transform_edt(marcadores == 0)
    permitida = (mask | (distancia <= radio_min)) & (distancia <= radio_max)
    regiones = watershed(-img, marcadores, mask=permitida)
    areas = np.bincount(regiones.ravel())
    fuera = areas < area_min
    fuera[0] = False
    regiones[fuera[regiones]] = 0
    return regiones