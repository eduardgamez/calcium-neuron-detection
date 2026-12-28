"""Clasificación de candidatas a partir de descriptores o recortes de imagen."""

import numpy as np
import torch
from torch import nn
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.features import centros


def recortes(regiones, correlacion, media):
    """Recortes 32 x 32 centrados en cada candidata, en el orden de sus etiquetas."""
    ids, puntos = centros(regiones)
    imagen = np.stack([correlacion, media]).astype(np.float32)
    imagen = np.pad(imagen, ((0, 0), (16, 16), (16, 16)), mode="reflect")
    etiquetas = np.pad(regiones, 16)
    parches = np.empty((len(ids), 3, 32, 32), dtype=np.float32)
    for j, (fila, col) in enumerate(np.rint(puntos).astype(int)):
        zona = imagen[:, fila:fila+32, col:col+32]
        # Normalizamos cada canal dentro del recorte. El tercero señala la candidata central.
        media_zona = zona.mean(axis=(1, 2), keepdims=True)
        desv = zona.std(axis=(1, 2), keepdims=True)
        parches[j, :2] = (zona - media_zona) / (desv + 1e-6)
        parches[j, 2] = etiquetas[fila:fila+32, col:col+32] == ids[j]
    return parches


def particiones(regiones):
    """Dejamos un cuadrante para validar y excluimos recortes solapados del entrenamiento."""
    _, puntos = centros(regiones)
    puntos = np.rint(puntos).astype(int)
    alto, ancho = regiones.shape
    grupo = 2 * (puntos[:, 0] >= alto // 2) + (puntos[:, 1] >= ancho // 2)
    for k in range(4):
        val = np.flatnonzero(grupo == k)
        if len(val):
            distancia = cKDTree(puntos[val]).query(puntos, p=np.inf)[0]
            train = np.flatnonzero(distancia >= 32)
            yield train, val


def entrenar_cnn(parches, y, filtros=8, epocas=12, semilla=42):
    """Red pequeña para una muestra de solo unos cientos de candidatas."""
    torch.manual_seed(semilla)
    red = nn.Sequential(
        nn.Conv2d(3, filtros, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(filtros, 2 * filtros, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(2 * filtros * 8 * 8, 32), nn.ReLU(), nn.Linear(32, 1)
    )
    x = torch.from_numpy(parches)
    t = torch.as_tensor(y, dtype=torch.float32)
    peso = (len(t) - t.sum()) / t.sum()
    perdida = nn.BCEWithLogitsLoss(pos_weight=peso)
    optimizador = torch.optim.Adam(red.parameters(), lr=0.001)
    for _ in range(epocas):
        for lote in torch.randperm(len(t)).split(32):
            imagenes = x[lote]
            # Reflejar una imagen no cambia si la región es una neurona.
            for eje in (2, 3):
                if torch.rand(1).item() < 0.5:
                    imagenes = imagenes.flip(eje)
            optimizador.zero_grad()
            error = perdida(red(imagenes).flatten(), t[lote])
            error.backward()
            optimizador.step()
    return red.eval()


def entrenar(nombre, X, parches, y, semilla=42, **opciones):
    """Ajusta un clasificador ("SVM", "Random Forest" o "CNN") solo con las filas recibidas."""
    if nombre == "CNN":
        return entrenar_cnn(parches, y, semilla=semilla, **opciones)
    if nombre == "SVM":
        return make_pipeline(StandardScaler(), SVC(class_weight="balanced", **opciones)).fit(X, y)
    return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=semilla, **opciones).fit(X, y)


def predecir(modelo, X, parches):
    """Un booleano por candidata. En la CNN, un logit >= 0 equivale a probabilidad >= 0,5."""
    if isinstance(modelo, nn.Module):
        with torch.no_grad():
            return modelo(torch.from_numpy(parches)).flatten().numpy() >= 0
    return modelo.predict(X).astype(bool)


def validar(nombre, regiones, X, parches, y, **opciones):
    """Cada candidata se predice una vez, cuando su cuadrante queda fuera del ajuste."""
    pred = np.zeros(len(y), dtype=bool)
    for train, val in particiones(regiones):
        modelo = entrenar(nombre, X[train], parches[train], y[train], **opciones)
        pred[val] = predecir(modelo, X[val], parches[val])
    return pred
