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


def entrenar_cnn(parches, y, epocas=12):
    """Red pequeña para una muestra de solo unos cientos de candidatas."""
    torch.manual_seed(42)
    red = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(16 * 8 * 8, 32), nn.ReLU(), nn.Linear(32, 1)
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


def entrenar(X, parches, y):
    """Ajusta los tres clasificadores solo con las filas recibidas."""
    if len(np.unique(y)) != 2:
        raise ValueError("Se necesitan ejemplos de las dos clases.")
    svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
    bosque = RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                    class_weight="balanced", random_state=42)
    return {"SVM": svm.fit(X, y), "Random Forest": bosque.fit(X, y),
            "CNN": entrenar_cnn(parches, y)}


def predecir(modelos, X, parches):
    """Un booleano por candidata y modelo. Un logit >= 0 equivale a probabilidad >= 0,5."""
    with torch.no_grad():
        salida = modelos["CNN"](torch.from_numpy(parches)).flatten().numpy()
    return {"SVM": modelos["SVM"].predict(X).astype(bool),
            "Random Forest": modelos["Random Forest"].predict(X).astype(bool),
            "CNN": salida >= 0}


def validar(regiones, X, parches, y):
    """Cada candidata se predice una vez, cuando su cuadrante queda fuera del ajuste."""
    predicciones = {}
    for train, val in particiones(regiones):
        modelos = entrenar(X[train], parches[train], y[train])
        for nombre, pred in predecir(modelos, X[val], parches[val]).items():
            if nombre not in predicciones:
                predicciones[nombre] = np.zeros(len(y), dtype=bool)
            predicciones[nombre][val] = pred
    return predicciones
