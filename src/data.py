"""Carga de vídeos y anotaciones de Neurofinder."""

import json
from pathlib import Path

import numpy as np
import tifffile

def load_video(dataset_dir):
    """Carga el vídeo (T, alto, ancho). La primera vez lo guarda en video.npy para cargarlo rápido después."""
    cache = Path(dataset_dir, "video.npy")
    if cache.exists():
        return np.load(cache)
    files = sorted(Path(dataset_dir, "images").glob("*.tif*"))
    video = np.stack([tifffile.imread(f) for f in files]).astype(np.float32)
    np.save(cache, video)
    return video

def load_regions(dataset_dir):
    """Carga las neuronas anotadas: una lista con un array por neurona de forma (n_píxeles, 2)."""
    path = Path(dataset_dir, "regions", "regions.json")
    with open(path) as f:
        regions = json.load(f)
    return [np.array(r["coordinates"]) for r in regions]

def regions_to_labels(regions, shape):
    """Imagen donde cada píxel vale 0 (fondo) o el número de la neurona a la que pertenece."""
    labels = np.zeros(shape, dtype=np.int32)
    for i, coords in enumerate(regions, start=1):
        labels[coords[:, 0], coords[:, 1]] = i
    return labels