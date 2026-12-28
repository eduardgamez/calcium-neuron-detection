"""Pipeline de segmentación: de un vídeo a sus regiones candidatas."""

from src.data import load_info, load_video
from src.preprocess import reescalar, top_hat
from src.summary import mean_image, correlation_image
from src.segment import binarize, detectar, unir_picos, split_candidates

ESCALA = 1.15  # píxeles por micrómetro de 02.00: todos los tamaños en píxeles se eligieron con ella

def candidates(dataset_dir, k=2, k_media=4):
    """Carga un vídeo y devuelve sus regiones candidatas y las imágenes resumen que usa.
    Los picos salen de la correlación y de la media, que encuentra neuronas que apenas parpadean.
    Todo se devuelve a la escala común: para volver a los píxeles del vídeo, a_tamano_original."""
    video = load_video(dataset_dir)
    media, correlacion = mean_image(video), correlation_image(video)
    factor = ESCALA / load_info(dataset_dir)["pixels-per-micron"]
    media, correlacion = reescalar(media, factor), reescalar(correlacion, factor)
    correlacion_p = top_hat(correlacion)
    picos = unir_picos(detectar(correlacion, k=k), detectar(top_hat(media), k=k_media))
    regiones = split_candidates(correlacion_p, binarize(correlacion_p, k=k), picos)
    return regiones, correlacion, media

