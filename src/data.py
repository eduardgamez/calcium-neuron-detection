"""Carga de vídeos y anotaciones de Neurofinder."""

import json
from pathlib import Path

import numpy as np
import tifffile

def load_video(dataset_dir):
    """Carga el vídeo (T, alto, ancho). La primera vez lo guarda en video.npy para cargarlo rápido después."""
    cache = Path(dataset_dir, "video.npy")
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    files = sorted(Path(dataset_dir, "images").glob("*.tif*"))
    if not files:
        raise FileNotFoundError(f"Faltan los TIFF o video.npy en {dataset_dir}")
    # Conservamos el tipo de los TIFF y escribimos un fotograma cada vez.
    primero = tifffile.imread(files[0])
    tmp = cache.with_suffix(".tmp.npy")
    video = np.lib.format.open_memmap(tmp, mode="w+", dtype=primero.dtype,
                                     shape=(len(files), *primero.shape))
    for i, fichero in enumerate(files):
        video[i] = tifffile.imread(fichero)
    del video
    tmp.replace(cache)
    return np.load(cache, mmap_mode="r")

def load_info(dataset_dir):
    """Datos de la grabación: fotogramas por segundo (rate-hz), píxeles por micrómetro (pixels-per-micron)..."""
    with open(Path(dataset_dir, "info.json")) as f:
        return json.load(f)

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
