# calcium-neuron-detection

Finds neurons in two-photon calcium imaging videos, using classical computer vision and machine learning.

In these videos, neurons flash when they fire. The goal is to find where each neuron is.

## How it works

1. **Summarize** the video in a single image, where pixels that flash together stand out.
2. **Clean** that image by removing noise and uneven background.
3. **Segment** it into candidate regions, one per possible neuron.
4. **Classify** each candidate as neuron or not, based on its shape and brightness.
5. **Extract** the activity curve (ΔF/F) of each neuron and detect when it fires.

**Status:** steps 1–3 work. On dataset 02.00 they find 575 candidates, which match 87 % of the annotated neurons (one-to-one, centers less than 5 pixels apart). The classifiers for step 4 (SVM, Random Forest and a CNN) come next. Step 5 is already implemented, but its results are provisional: until step 4 is ready, it runs on all the candidates.

## Data

Three annotated videos from [Neurofinder](https://github.com/codeneuro/neurofinder), each with its own job:

| Dataset | Used for |
|---|---|
| 02.00 | Exploring and tuning every parameter |
| 02.01 | Final evaluation |
| 04.00 | Checking that it works on another lab's recordings |

The annotations of 02.01 and 04.00 are never used for tuning.

## Getting started

Requires Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the three datasets and unzip them into `data/` (e.g. `data/neurofinder.02.00/`). The first time a video is loaded, it is saved as `video.npy` in the same folder (about 8 GB for 02.00), so later loads are fast.

Then run the notebooks in order (they are in Spanish):

- [01_exploracion](notebooks/01_exploracion.ipynb): explores the video and builds the segmentation.
- [02_clasificacion](notebooks/02_clasificacion.ipynb): labels and describes the candidates.
- [actividad](notebooks/actividad.ipynb): extracts the activity curves and detects activations.

The reusable code is in `src/`, one module per step (`summary`, `preprocess`, `segment`, `features`, `activity`). `pipeline.candidates()` runs steps 1–3 on a dataset.
