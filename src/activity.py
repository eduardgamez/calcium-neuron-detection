"""Curvas de actividad de cada neurona a partir del vídeo y sus regiones."""

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, minimum_filter1d, maximum_filter1d
from scipy.signal import find_peaks
from scipy.sparse import csr_matrix, vstack

def mean_traces(video, mascaras, bloque=100):
    """Brillo medio de cada máscara en cada fotograma: matriz (máscaras, fotogramas). Lee el vídeo una sola vez, por bloques."""
    pesos = vstack([csr_matrix(m.ravel() / m.sum()) for m in mascaras]).tocsr()
    return np.hstack([pesos @ np.asarray(video[t:t+bloque]).reshape(-1, pesos.shape[1]).T
                      for t in range(0, len(video), bloque)])

def neuropil_ring(regiones, i, hueco=2, n_pixeles=350):
    """Anillo de la neurona i: los n_pixeles de fondo más cercanos a ella, dejando un hueco."""
    distancia = distance_transform_edt(regiones != i)
    distancia[(regiones > 0) | (distancia <= hueco)] = np.inf
    cercanos = np.argpartition(distancia, n_pixeles, axis=None)[:n_pixeles]
    anillo = np.zeros(regiones.shape, dtype=bool)
    anillo.flat[cercanos] = True
    return anillo

def subtract_neuropil(F, F_neu, r=0.7):
    """Resta a cada neurona las variaciones de su anillo."""
    return F - r * (F_neu - np.median(F_neu, axis=1, keepdims=True))

def baseline(F_corr, fs, segundos=60, sigma=10):
    """Nivel de reposo de cada neurona en cada fotograma: suavizado, mínimo móvil y máximo móvil."""
    ventana = int(segundos * fs)
    suave = gaussian_filter1d(F_corr, sigma, axis=1)
    minimo = minimum_filter1d(suave, ventana, axis=1)
    return maximum_filter1d(minimo, ventana, axis=1)

def detect_events(dff, k=3, sigma=2):
    """Fotogramas en los que se activa cada neurona: picos que destacan sobre su ruido."""
    suave = gaussian_filter1d(dff, sigma, axis=1)
    mediana = np.median(suave, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(suave - mediana), axis=1, keepdims=True)
    return [find_peaks(s, height=m + k * d, prominence=k * d)[0]
            for s, m, d in zip(suave, mediana.ravel(), mad.ravel())]

