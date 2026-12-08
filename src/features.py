"""Etiquetas y descriptores de las regiones candidatas."""

import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import regionprops_table


def label_candidates(regiones, anotadas, d=5):
    """Marca como neurona cada candidata cuyo centro está a menos de d píxeles del centro de una neurona anotada."""
    props = regionprops_table(regiones, properties=["label", "centroid"])
    centros_cand = np.column_stack([props["centroid-0"], props["centroid-1"]])
    centros_gt = np.array([r.mean(axis=0) for r in anotadas])
    distancia, _ = cKDTree(centros_gt).query(centros_cand)
    return props["label"], distancia <= d

def describe(regiones, correlacion, media):
    """Descriptores de forma e intensidad de cada candidata, en el mismo orden que label_candidates."""
    props = regionprops_table(regiones, intensity_image=np.dstack([correlacion, media]),
                              properties=["label", "area", "perimeter", "eccentricity", "solidity",
                                          "intensity_mean", "intensity_max"])
    circularidad = 4 * np.pi * props["area"] / np.maximum(props["perimeter"], 1) ** 2
    X = np.column_stack([props["area"], circularidad, props["eccentricity"], props["solidity"],
                         props["intensity_mean-0"], props["intensity_max-0"], props["intensity_mean-1"]])
    return props["label"], X