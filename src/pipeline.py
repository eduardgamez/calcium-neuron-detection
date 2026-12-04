"""Pipeline de segmentación: de un vídeo a sus regiones candidatas."""

from src.data import load_video
from src.preprocess import denoise, estimate_background
from src.summary import mean_image, correlation_image
from src.segment import binarize, detectar, split_candidates


def candidates(dataset_dir, k=2):
    """Carga un vídeo y devuelve sus regiones candidatas y las imágenes resumen que usa."""
    video = load_video(dataset_dir)
    media, correlacion = mean_image(video), correlation_image(video)
    correlacion_p = denoise(correlacion) - estimate_background(denoise(correlacion))
    regiones = split_candidates(correlacion_p, binarize(correlacion_p, k=k), detectar(correlacion, k=k))
    return regiones, correlacion, media

