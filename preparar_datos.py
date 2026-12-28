"""Prepara los ZIP originales de Neurofinder sin descomprimir los TIFF en disco."""

import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import tifffile


def preparar(archivo):
    carpeta = Path(__file__).parent / "data" / archivo.stem
    cache = carpeta / "video.npy"
    if all((carpeta / nombre).is_file() for nombre in
           ("video.npy", "regions/regions.json", "info.json")):
        print(archivo.stem, "ya preparado")
        return

    with ZipFile(archivo) as zip_datos:
        prefijo = archivo.stem + "/"
        info = zip_datos.read(prefijo + "info.json")
        regiones = zip_datos.read(prefijo + "regions/regions.json")
        nombres = sorted(n for n in zip_datos.namelist()
                         if n.startswith(prefijo + "images/image") and n.endswith((".tif", ".tiff")))
        if len(nombres) != json.loads(info)["dimensions"][-1]:
            raise ValueError(f"Número de fotogramas incorrecto en {archivo.name}")

        (carpeta / "regions").mkdir(parents=True, exist_ok=True)
        temporal = carpeta / "partial.npy"
        for i, nombre in enumerate(nombres):
            imagen = tifffile.imread(io.BytesIO(zip_datos.read(nombre)))
            if i == 0:
                video = np.lib.format.open_memmap(temporal, mode="w+", dtype=imagen.dtype,
                                                  shape=(len(nombres), *imagen.shape))
            if imagen.shape != video.shape[1:] or imagen.dtype != video.dtype:
                raise ValueError(f"Fotograma incompatible en {nombre}")
            video[i] = imagen
        del video
        (carpeta / "info.json").write_bytes(info)
        (carpeta / "regions" / "regions.json").write_bytes(regiones)
        temporal.replace(cache)
        print(archivo.stem, len(nombres), "fotogramas preparados")


if __name__ == "__main__":
    origen = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data")
    for serie in ("02.00", "02.01", "04.00"):
        preparar(origen / f"neurofinder.{serie}.zip")
