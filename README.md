# calcium-neuron-detection

Finds neurons in two-photon calcium imaging videos, using classical computer vision and machine learning.

## How it works

1. **Summarize** the video in a single image, where pixels that light up together stand out.
2. **Clean** the image by removing noise and uneven background.
3. **Segment** it into candidate regions.
4. **Classify** each candidate as neuron or not, based on its shape and brightness.

**Status:** steps 1–3 work. For step 4, the candidate features are ready; the classifiers (SVM, Random Forest and a CNN) and activity extraction come next.

## Getting started

Requires Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download datasets 02.00, 02.01 and 04.00 from [Neurofinder](https://github.com/codeneuro/neurofinder) and unzip them into `data/` (e.g. `data/neurofinder.02.00/`).

Then open the notebooks, in order (they are in Spanish):

- [01_exploracion](notebooks/01_exploracion.ipynb): explores the video and builds the segmentation.
- [02_clasificacion](notebooks/02_clasificacion.ipynb): labels and describes the candidates.

The reusable code is in `src/`.
