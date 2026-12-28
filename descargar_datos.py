"""Descarga los cuatro vídeos de Neurofinder y los deja colocados en data/."""

import shutil
import zipfile
from pathlib import Path

import requests

URL = "https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.{}.zip"
DATA = Path(__file__).parent / "data"

for serie in ["02.00", "02.01", "04.00", "01.00"]:
    destino = DATA / f"neurofinder.{serie}"
    if destino.exists():
        print(serie, "ya está en data/")
        continue
    # Se descarga y descomprime aparte: si se corta a medias, no queda un vídeo incompleto en su sitio
    tmp = DATA / "tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    print("Descargando", serie, "...")
    with requests.get(URL.format(serie), stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp / "video.zip", "wb") as f:
            for bloque in r.iter_content(2**20):
                f.write(bloque)
    with zipfile.ZipFile(tmp / "video.zip") as z:
        z.extractall(tmp)
    next(tmp.rglob("info.json")).parent.rename(destino)
    shutil.rmtree(tmp)
    print(serie, "listo")
