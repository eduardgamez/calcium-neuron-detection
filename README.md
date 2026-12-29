# calcium-neuron-detection

Finds neurons in two-photon calcium imaging videos, using classical computer vision and machine learning.

In these videos, neurons flash when they fire. The goal is to find each neuron and extract its activity over time.

Final project for the Image Analysis course at UPM, by Eduard Gámez and Javier Riscos. [Full report (Spanish)](docs/memoria_detecci%C3%B3n_neuronas.pdf).

## How it works

```mermaid
flowchart TD
    A["Calcium video"] --> B["Summary images<br/><small>mean, correlation</small>"]
    B --> C["Preprocessing<br/><small>denoising, background removal</small>"]
    C --> D["Segmentation<br/><small>watershed</small>"]
    D --> E["SVM / Random Forest<br/><small>7 descriptors</small>"]
    D --> F["CNN<br/><small>32 × 32 crops</small>"]
    E --> G["Detected neurons"]
    F --> G
    G --> H["Activity curves<br/><small>ΔF/F</small>"]
    G --> I["Evaluation<br/><small>F1 score</small>"]
```

1. **Summarize** the video in two images: the mean brightness, and the **local correlation** of each pixel with its 8 neighbors. Pixels of the same neuron light up together, while noise does not.
2. **Rescale** both images to a common scale (1.15 pixels per micrometer), so the same sizes in pixels work for every video.
3. **Clean** them with a Gaussian filter, which removes grain, and a **top-hat** transform, which subtracts the uneven background.
4. **Segment** them into candidates. A robust threshold (median + k·MAD) gives a mask, a **Laplacian of Gaussian** finds the center of each blob, and a **watershed** grows a region from each center, separating neurons that touch.
5. **Classify** each candidate as neuron or not. We compare an **SVM** and a **Random Forest**, trained on seven shape and intensity descriptors, with a small **CNN** trained on 32 × 32 crops.
6. **Extract** the activity curve (ΔF/F) of each neuron: subtract the light of the surrounding tissue, estimate the resting level with a moving minimum and maximum, and detect activations as peaks that stand out from the noise.

![Mean brightness, local correlation, mask and candidates](docs/pipeline.png)

*The same area of 02.00 at each step. In the mask, annotated neurons are outlined in red. In the last image, green candidates are accepted by the classifier and gray ones are rejected.*

## Results

F1 score of the whole system. A detection is correct if its center is less than 5 pixels (of the original video) away from an annotated neuron, matched one-to-one.

| Dataset | No classifier | SVM | Random Forest (chosen) | CNN |
|---|---:|---:|---:|---:|
| 02.00 (validation) | 0.443 | 0.697 | 0.708 | 0.703 |
| 02.01 | 0.328 | 0.571 | 0.570 | 0.554 |
| 04.00 | 0.230 | 0.296 | 0.289 | 0.268 |
| 01.00 | 0.333 | 0.427 | 0.445 | 0.478 |

We use the Random Forest, chosen on 02.00 by cross-validation over four zones of the image. The three models are practically tied there, and none of them wins on every test video: the SVM is the best on 02.01 and 04.00 by a very small margin, and the CNN on 01.00. Filtering the candidates improves the F1 score on every video, but the system only partly generalizes: the Random Forest scores 0.570 on another recording from the same lab, and 0.445 and 0.289 on recordings from two other labs.

For reference, published methods (CNMF, Suite2p, HNCcorr) score 0.52–0.75 on the test videos of series 02, 0.39–0.56 on 01 and 0.38–0.68 on 04 ([Spaen et al., Table 4](https://arxiv.org/abs/1703.01999)). These are different videos, so the comparison is only indicative.

## Neurons that respond to the stimulus

![Mean activity of each neuron over the 28.4 s cycle](docs/stimulus_response.png)

In 01.00 the mouse was watching moving gratings while its visual cortex was recorded. Each neuron responds mostly to one of every four activity bands: 71% of the active neurons peak at the same moment of the 28.4 s cycle in both halves of the video, against about 25% by chance. Neurons are sorted using the first half, and the figure shows the second. This fits neurons that prefer one of four gratings, although the dataset does not include the stimulus times to confirm it.

## Data

Four annotated videos from [Neurofinder](https://github.com/codeneuro/neurofinder), each with its own job:

| Dataset | Lab | Used for |
|---|---|---|
| [02.00](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.02.00.zip) | Svoboda | Exploring and tuning every parameter |
| [02.01](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.02.01.zip) | Svoboda | Final evaluation |
| [04.00](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.04.00.zip) | Harvey | First generalization test, on another lab's recording |
| [01.00](https://s3.amazonaws.com/neuro.datasets/challenges/neurofinder/neurofinder.01.00.zip) | Häusser | Second generalization test, evaluated only once |

Only the annotations of 02.00 are used for tuning. We added the common scale after a first test on 02.01 and 04.00, with poor results on 04.00, so 01.00 is the clean generalization test.

## Getting started

Requires Python 3.13.

macOS and Linux:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Download the four videos (5.5 GB) into `data/`:

```bash
python descargar_datos.py
```

It skips the videos that are already there. You can also download them by hand with the links above and unzip them into `data/`, so that you get `data/neurofinder.02.00/images/` and so on.

The first time a video is loaded, it is saved as `video.npy` in its folder, so later loads are fast. Allow about 22 GB for the unzipped images and these copies.

Then run the notebooks in order, with the `.venv` environment as the kernel (they are in Spanish):

- [01_exploracion](notebooks/01_exploracion.ipynb): explores the video and builds the segmentation.
- [02_clasificacion](notebooks/02_clasificacion.ipynb): trains and compares the classifiers, and evaluates them on the other videos.
- [03_actividad](notebooks/03_actividad.ipynb): extracts the activity curves of all the videos and detects activations.

Metrics, accepted candidates and activations (as frame numbers, starting at 0) are saved in `results/`. The full curves are saved as `curvas.npz` in each dataset folder.

The reusable code is in `src/`, one module per step (`summary`, `preprocess`, `segment`, `features`, `classify`, `activity`). `pipeline.candidates()` runs steps 1–4 on a dataset.
