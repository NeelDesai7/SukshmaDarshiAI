# Drift-Sense: AI-Powered Navigation-Error Recovery for Wafer Inspection Tools

A classical computer-vision pipeline that locates a small reference SEM
pattern inside a much larger, 10x-lower-magnification search image and
reports its center coordinates — recovering a wafer-inspection tool's exact
field of view after stage drift, without any deep learning.

```
python inference.py reference.png search.png
523 611
```

## Overview

Real inspection tools occasionally drift off their commanded coordinate due
to stage backlash, thermal drift, or mechanical tolerance. Drift-Sense
recovers the true location by matching a known reference pattern (what the
tool expected to see, captured at high magnification) against a wider
search image (what it currently sees, captured at 10x lower magnification),
using a fast, dependency-light, fully classical pipeline. Because all dies
on a wafer carry the same repeating circuit layout, the difficulty isn't
finding *a* match — it's finding the *right* one among hundreds of visually
identical repeats of the periodic array.

```
Reference Image (native resolution)          Search Image (10x lower magnification)
      |                                            |
 Preprocessing                              Preprocessing
      |                                            |
 (normalize + bilateral denoise)            (normalize + bilateral denoise)
      |                                            |
      +--------------------+---------------------+
                             |
                Multi-scale Template Matching
                       (search scale ~0.1x)
                             |
                     Heatmap Generation
                             |
                      Peak Detection
                     (nearest-to-center
                      tie-break on ties)
                             |
                   Predicted (x, y) center
```

No YOLO, transformers, LoFTR, SuperGlue, or any trained/heavy model is used
— every stage is deterministic OpenCV/NumPy/SciPy, so the whole project runs
instantly on CPU with no training step. This also means the "DL Model
Weights" and "Training Script" submission checklist items are **not
applicable** to this repository.

## Installation

Requires Python 3.10+.

```bash
pip install -r requirements.txt
```

`requirements.txt` is a pinned pip-freeze of the exact versions used in
development, for reproducibility. The optional interactive demo UI
(`app.py`) has its own `requirements-ui.txt` — see [Demo UI](#demo-ui-optional).

## Folder structure

```
.
├── dataset_generator.py   # synthetic DRAM/FinFET-style dataset generator
├── inference.py           # classical CV localization pipeline (CLI) -- THE script Applied Materials runs
├── evaluate.py             # batch accuracy evaluation over a dataset
├── app.py                 # optional interactive demo UI (Streamlit)
├── requirements.txt        # pinned core dependencies
├── requirements-ui.txt     # optional, only for app.py
├── CITATIONS.md            # references justifying every augmentation/noise/structural choice
├── README.md
├── dataset/                       # created by dataset_generator.py
│   ├── reference/ref_0000.png ...
│   ├── search/search_0000.png ...
│   └── metadata.csv
└── results/                       # created by inference.py / evaluate.py
    ├── example_000.png ...        # reference | search+markers | heatmap
    └── evaluation_details.csv
```

## The 10x magnification relationship

This is the single most important detail of the task, so it's worth being
explicit: **the reference image is captured at native/high magnification
(1 pixel = 1 physical unit of the die); the search image is captured at
10x LOWER magnification (1 pixel = 10 physical units)**, covering the same
kind of field but 10x wider in each dimension. The reference pattern
therefore appears roughly **10x smaller** inside the search image than it
does in the reference image itself.

`dataset_generator.py` implements this by defining the die pattern as a
smooth, continuous function of *physical* coordinates and evaluating it at
whichever pixel grid/resolution is needed — the reference and search images
are rendered from the exact same underlying pattern, just sampled at 1x and
0.1x resolution respectively. This keeps them perfectly geometrically
consistent and naturally anti-aliases the fine periodic structure the way a
real lower-magnification SEM capture would.

`inference.py` accounts for this by searching multi-scale factors around
**~0.1x** (`DEFAULT_SCALES = np.linspace(0.07, 0.14, 15)`), not the ~1x
range that would apply if the two images were captured at the same
magnification.

## 1. Dataset generation

`dataset_generator.py` supports two die architectures, selected by
`--architecture`:

- **`dram`** (default): periodic horizontal word-lines and vertical
  bit-lines crossing at right angles, with a via/contact dot at every
  intersection. The canvas is assembled from small (100-physical-unit)
  independently-phased "bank" tiles rather than one globally uniform grid —
  real DRAM dies are similarly partitioned into banks/mats (see
  `CITATIONS.md`), and a single uniform grid would be uniformly ambiguous to
  match everywhere.
- **`finfet`**: dense parallel vertical fin lines crossed by sparse
  horizontal gate bars. The fins alone are perfectly periodic (and give zero
  distinguishing signal on their own); the sparse, non-periodic gate bars
  are what actually pin down a unique location, mirroring the real device's
  identifiable gate-crossing landmark.

```bash
python dataset_generator.py --num_samples 60 --output_dir dataset --seed 42 --architecture dram
```

| Argument | Default | Description |
|---|---|---|
| `--num_samples` | 100 | Number of reference/search pairs to generate |
| `--output_dir` | `dataset` | Output directory |
| `--seed` | 42 | Random seed (reproducible per-sample via `seed + idx`) |
| `--architecture` | `dram` | `dram`, `finfet`, or `random` (mixes both per sample) |

Both images are put through **independent** augmentation (their own random
rotation, scale, brightness, and noise draws — never reused between the
two), with the search image receiving stronger noise and blur than the
reference, and both getting an SEM-style edge-brightening pass. See
`CITATIONS.md` for the justification behind every one of these choices.

Output:

- `dataset/reference/ref_XXXX.png` — ~100x100 px reference patches (native resolution)
- `dataset/search/search_XXXX.png` — exactly 1000x1000 px search images (10x lower magnification)
- `dataset/metadata.csv` — `sample_id, architecture, reference_path, search_path, center_x, center_y`

## 2. Inference

```bash
python inference.py reference.png search.png
```

Prints the predicted center as `x y` on stdout, e.g.:

```
523 611
```

This is the script Applied Materials will run directly on their test data —
it takes only a reference path and a search path, requires no manual edits,
and needs nothing beyond `requirements.txt`.

Pipeline (`inference.py`):

1. Load reference and search images, convert to grayscale.
2. Normalize intensity (min-max stretch).
3. Denoise with an **edge-preserving bilateral filter**. (Not Canny — see
   below.)
4. Multi-scale template matching: resize the reference across a range of
   scales centered on **~0.1x** (see above) and run `cv2.matchTemplate`
   (`TM_CCOEFF_NORMED`) at each, keeping the scale with the strongest peak.
5. Build the similarity heatmap for the best scale.
6. Detect local maxima; if several peaks are within a tight margin of the
   global best, pick the one closest to the search image's center (the
   tie-break rule specified in the brief).
7. Return the predicted center `(x, y)`.

**Why bilateral-filtered intensity instead of Canny edges:** after resizing
the reference down to match the search image's ~0.1x scale, the effective
template is only about **7-14 pixels across**. A Canny edge map computed on
a template that small carries almost no usable signal — empirically, edge-
based matching scored **0% within 20px** on this dataset regardless of how
the denoise/threshold parameters were tuned, while switching to
bilateral-filtered raw intensity (which suppresses sensor noise but keeps
the defect-landmark's edge sharp, unlike a plain Gaussian blur) raised that
to **~38%**. This was verified empirically, not assumed — see "Measured
results" below. `apply_clahe`/`auto_canny` are kept in `inference.py` for
debug visualization but are not part of the matching path.

Debug visualization:

```bash
python inference.py reference.png search.png --debug --output_dir results
```

Saves a 3-panel figure (reference / search with predicted marker / heatmap)
to `results/debug_heatmap.png`.

## 3. Evaluation

```bash
python evaluate.py --dataset_dir dataset --results_dir results --num_visualize 6
```

| Argument | Default | Description |
|---|---|---|
| `--dataset_dir` | `dataset` | Directory with `metadata.csv` + images |
| `--results_dir` | `results` | Where to write outputs |
| `--num_visualize` | 5 | Number of annotated example figures to save |

Runs the full inference pipeline over every sample in `metadata.csv`,
computes the Euclidean localization error against ground truth, and prints:

```
==================================================
Drift-Sense Localization Evaluation Summary
==================================================
Samples evaluated                     60
Mean error (px)                     296.76
Median error (px)                   292.14
Within 5 px (%)                      38.33
Within 10 px (%)                     38.33
Within 20 px (%)                     38.33
==================================================
```

It also writes `results/evaluation_details.csv` (per-sample prediction +
error) and saves annotated example visualizations (reference, search with
predicted vs. ground-truth markers, and heatmap) to `results/` for
presentation screenshots.

## Measured results

Reproduced by running the exact commands above with `--seed 42`.

| Architecture | Samples | Mean error (px) | Median error (px) | Within 20px |
|---|---|---|---|---|
| **DRAM** (default) | 60 | 296.8 | 292.1 | **38.3%** |
| FinFET | 40 | 446.4 | 497.0 | 10.0% |

Per-pair inference time: **~0.28-0.58s** (measured over 10 pairs on CPU).
Per-pair dataset generation time: **~0.44s**.

**These numbers are bimodal, not "usually a bit off"**: inspecting
`results/evaluation_details.csv`, predictions land either almost exactly on
the ground truth (sub-2px error) or hundreds of pixels away — there is no
middle ground. That is the honest signature of this task: when the
defect-landmark disambiguates cleanly, the match is essentially perfect;
when it doesn't (heavy noise obscuring the landmark, or a decoy/periodic
region scoring higher by chance), the algorithm has no graceful fallback and
picks a confidently wrong peak. This is exactly the "breaks down in highly
periodic layouts" failure mode the brief describes, and is why the brief
asks for both a success and a failure example rather than a single accuracy
number.

**Success example** (`dataset` sample 1): predicted `(637, 67)` vs ground
truth `(637, 67)` — 0px error.

**Honest failure example** (`dataset` sample 18): predicted `(964, 766)` vs
ground truth `(329, 48)` — 958px error. The true defect-landmark was too
faint after search-image noise/blur to out-score a spurious high-correlation
region elsewhere in the periodic array.

DRAM outperforms FinFET here primarily because the preprocessing
(`DENOISE_PARAMS` in `inference.py`) was tuned against the DRAM dataset;
FinFET is fully implemented and functional but would benefit from its own
tuning pass — noted here rather than glossed over.

## Demo UI (optional)

`app.py` is a small Streamlit wrapper around `inference.py`'s exact
`locate_reference()` function — same pipeline, same results, just a
point-and-click interface for demos instead of the CLI. It is **not** part
of the required deliverable (`dataset_generator.py` / `inference.py` /
`evaluate.py` remain fully standalone with no dependency on it).

```bash
pip install -r requirements-ui.txt
streamlit run app.py
```

## Notes on the classical-CV design choices

See `CITATIONS.md` for the full reference list. Summary of the key
decisions:

- **Physical-coordinate analytic rendering** — the die pattern is a
  continuous function of physical (x, y), evaluated at native (1x) or
  low-magnification (0.1x) resolution as needed, rather than rasterizing a
  giant canvas and downsampling it. This keeps the reference and search
  images exactly consistent at any zoom and naturally anti-aliases
  structure finer than one output pixel.
- **Bank-structured (not globally periodic) DRAM pattern** — a perfectly
  uniform periodic grid is ambiguous to template-match everywhere with equal
  score; real DRAM dies are organized into distinct banks/mats with
  independent phase, which is what actually makes a specific location
  identifiable.
- **Sparse, non-periodic landmarks** — a defect blob (DRAM) or gate bar
  (FinFET) placed near the true location is the one feature that isn't
  repeated everywhere, and is therefore the actual signal the matching
  algorithm locks onto.
- **Bilateral over Gaussian/Canny for the ~7-14px matching template** —
  empirically verified to be the difference between 0% and ~38% accuracy at
  this scale; see "Measured results" above.
