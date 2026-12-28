"""Etiquetas, descriptores y evaluación de las regiones candidatas."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from skimage.measure import regionprops_table

from src.preprocess import normalizar


def centros(regiones):
    """Etiqueta y centro (fila, columna) de cada región."""
    props = regionprops_table(regiones, properties=["label", "centroid"])
    return props["label"], np.column_stack([props["centroid-0"], props["centroid-1"]])

def emparejar(centros_a, centros_b, d=5):
    """Empareja los centros a distancia < d, maximizando parejas y minimizando la distancia."""
    dist = cdist(centros_a, centros_b)
    i, j = linear_sum_assignment(np.where(dist < d, dist, 1e6))
    ok = dist[i, j] < d
    return i[ok], j[ok]

def label_candidates(regiones, anotadas, d=5):
    """Marca como neurona la candidata emparejada con cada neurona anotada. Las demás cercanas son duplicados y cuentan como no neurona."""
    ids, centros_cand = centros(regiones)
    centros_gt = np.array([r.mean(axis=0) for r in anotadas]).reshape(-1, 2)
    i, _ = emparejar(centros_cand, centros_gt, d)
    es_neurona = np.zeros(len(ids), dtype=bool)
    es_neurona[i] = True
    return ids, es_neurona

def evaluar(regiones, anotadas, d=5):
    """Precisión, recall y F1 de las regiones detectadas frente a las anotadas, con emparejamiento uno a uno."""
    _, centros_pred = centros(regiones)
    centros_gt = np.array([r.mean(axis=0) for r in anotadas]).reshape(-1, 2)
    aciertos = len(emparejar(centros_pred, centros_gt, d)[0])
    if not aciertos:
        return 0., 0., 0.
    precision, recall = aciertos / len(centros_pred), aciertos / len(centros_gt)
    return precision, recall, 2 * precision * recall / (precision + recall)

def filtrar(regiones, ids):
    """Mapa solo con las regiones cuyas etiquetas están en ids."""
    return np.where(np.isin(regiones, ids), regiones, 0)

def describe(regiones, correlacion, media, normaliza=normalizar):
    """Descriptores de forma e intensidad de cada candidata, en el mismo orden que label_candidates.
    La correlación y el brillo se miden respecto al fondo de su propio vídeo."""
    props = regionprops_table(regiones, intensity_image=np.dstack([normaliza(correlacion), normaliza(media)]),
                              properties=["label", "area", "perimeter", "eccentricity", "solidity",
                                          "intensity_mean", "intensity_max"])
    circularidad = 4 * np.pi * props["area"] / np.maximum(props["perimeter"], 1) ** 2
    X = np.column_stack([props["area"], circularidad, props["eccentricity"], props["solidity"],
                         props["intensity_mean-0"], props["intensity_max-0"], props["intensity_mean-1"]])
    return props["label"], X
