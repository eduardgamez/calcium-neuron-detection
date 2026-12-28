"""Segmentación: de una imagen preprocesada a regiones candidatas."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from skimage.feature import peak_local_max
from skimage.morphology import opening, closing, remove_small_holes, disk
from skimage.segmentation import watershed

def umbral(img, k):
    """Mediana más k dispersiones robustas (MAD): describe el fondo, porque casi toda la imagen es fondo."""
    mediana = np.median(img)
    return mediana + k * 1.4826 * np.median(np.abs(img - mediana))

def binarize(img, k=3, radio=1, hueco_max=30):
    """Máscara de candidatas: umbral sobre el ruido de fondo, quitar motas, cerrar bordes rotos y rellenar agujeros pequeños."""
    mask = img > umbral(img, k)
    mask = opening(mask, disk(radio))
    mask = closing(mask, disk(radio))
    return remove_small_holes(mask, max_size=hueco_max)

def detectar(img, sigma=3, k=2):
    """Centros (fila, columna) de las manchas del tamaño de una neurona."""
    resp = -ndimage.gaussian_laplace(img, sigma)
    return peak_local_max(resp, min_distance=4, threshold_abs=umbral(resp, k), exclude_border=5)

def unir_picos(picos, otros, d=4):
    """Añade a picos los de otros que no tienen ninguno a menos de d píxeles (serían la misma neurona)."""
    lejos = cKDTree(picos).query(otros)[0] > d
    return np.vstack([picos, otros[lejos]])

def split_candidates(img, mask, picos, radio_max=8, radio_min=3, area_min=13):
    """Divide la máscara en una región por pico con watershed. Cada pico dispone de un disco de radio_min aunque quede fuera de la máscara, salvo los píxeles que le quite un pico vecino, y no crece más allá de radio_max."""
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