# calcium-neuron-detection

Finds neurons in two-photon calcium imaging videos, using classical computer vision and machine learning.

In these videos, neurons flash when they fire. The goal is to find where each neuron is.

## How it works

1. **Summarize** the video in a single image, where pixels that flash together stand out.
2. **Clean** that image by removing noise and uneven background.
3. **Segment** it into candidate regions, one per possible neuron.
4. **Classify** each candidate as neuron or not, based on its shape and brightness.
5. **Extract** the activity curve (ΔF/F) of each accepted region and find fluorescence peaks.

We compare an SVM and a Random Forest trained on seven descriptors with a small CNN trained on 32 × 32 crops. Each detection can match one annotation whose center is strictly less than 5 pixels away. We repeat the matching after filtering the candidates.

| Dataset | Unfiltered F1 | SVM | Random Forest | CNN |
|---|---:|---:|---:|---:|
| 02.00 | 0.443 | 0.684 | 0.703 | 0.727 |
| 02.01 | 0.328 | 0.587 | 0.611 | 0.595 |
| 04.00 | 0.243 | 0.253 | 0.271 | 0.224 |

We selected the CNN using four spatial folds on 02.00, excluding overlapping training crops. Random Forest obtained the highest F1 on both held-out videos. The CNN reduced F1 on 04.00 compared with keeping all candidates. See [Memoria_FAI.pdf](Memoria_FAI.pdf) for the analysis.

## Data

Three annotated videos from [Neurofinder](https://github.com/codeneuro/neurofinder), each with its own job:

| Dataset | Used for |
|---|---|
| 02.00 | Exploring and tuning every parameter |
| 02.01 | Final evaluation |
| 04.00 | Checking that it works on another lab's recordings |

The annotations of 02.01 and 04.00 are never used for tuning.

## Getting started

We tested the following setup on Windows with Python 3.12.6 and CPU. The original Python 3.13 dependency list remains in `requirements.txt`.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-py312.txt
.\.venv\Scripts\python.exe preparar_datos.py
```

Before the last command, place the three original ZIP files in `data/` if missing. See [DATOS.txt](DATOS.txt) for direct downloads. You can also pass the folder containing the ZIP files as an argument to `preparar_datos.py`. The script reads TIFFs directly from the archives, writes a memory-mapped video and saves the annotations and metadata for each dataset. Allow about 14.5 GB for the archives plus the prepared videos.

Choose the virtual environment as the VS Code notebook kernel. Run the notebooks in order with `notebooks/` as the working directory.

- [01_exploracion](notebooks/01_exploracion.ipynb): explores the video and builds the segmentation.
- [02_clasificacion](notebooks/02_clasificacion.ipynb) trains the classifiers, evaluates all three videos and exports metrics, confusion matrices and decisions to `results/`.
- [actividad](notebooks/actividad.ipynb) uses those decisions to compute curves and peaks. Run with `SERIE` set to each of `"02.00"`, `"02.01"` and `"04.00"` in turn. It writes one CSV per video to `results/` and a `curvas.npz` archive in each dataset folder. Peak indices are zero-based. The annotation files only provide spatial labels.

The reusable code is in `src/`. `pipeline.candidates()` runs steps 1–3 on a dataset. The other steps use `features`, `classify` and `activity`.
