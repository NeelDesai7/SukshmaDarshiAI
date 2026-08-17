"""
inference.py

Standalone inference script for Drift-Sense navigation-error recovery.

Classical computer-vision pipeline (no deep learning):

    reference image  -> grayscale -> normalize -> bilateral denoise  \
                                                                        > multi-scale
    search image     -> grayscale -> normalize -> bilateral denoise  /   template match
                                                                              |
                                                                          heatmap
                                                                              |
                                                                        peak detection
                                                                              |
                                                                       predicted (x, y)

Note on preprocessing: the search image is captured at 10x LOWER
magnification than the reference, so after resizing the reference down to
match, the effective template is only ~7-14 px across. Canny edges computed
on a template that small carry almost no usable signal (empirically verified
-- see README "Measured results" and CITATIONS.md), so matching is instead
done directly on a bilateral-filtered (edge-preserving denoised) intensity
map, which comfortably outperforms edge-based matching at this scale while
remaining a fully classical technique.

Usage:
    python inference.py reference.png search.png
    python inference.py reference.png search.png --debug --output_dir results
"""

from __future__ import annotations

import argparse
import os
from typing import Optional

import cv2
import numpy as np
from scipy.ndimage import maximum_filter

# Scale factors tried when resizing the reference edge-map during multi-scale
# template matching. The search image is captured at 10x LOWER magnification
# than the reference (same physical field of view, 10x more of it packed into
# the same pixel budget), so the reference pattern appears shrunk to roughly
# 1/10th its native size somewhere inside the search image. The +/-3-5%
# independent rotation/scale jitter applied to each image on top of that
# nominal 10x relationship is covered by searching a band around 0.1x rather
# than a single fixed value.
DEFAULT_SCALES = np.linspace(0.07, 0.14, 15)


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------

def load_grayscale(path: str) -> np.ndarray:
    """Load an image from disk as single-channel grayscale."""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def normalize_intensity(img: np.ndarray) -> np.ndarray:
    """Stretch pixel intensities to fill the full 0-255 range."""
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid_size: tuple = (8, 8)) -> np.ndarray:
    """Contrast-Limited Adaptive Histogram Equalization. Not used in the main
    matching path (see `preprocess`) but kept available for debug/visual
    inspection of illumination-normalized images."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(img)


def auto_canny(img: np.ndarray, sigma: float = 0.33) -> np.ndarray:
    """Canny edge detection with thresholds derived automatically from the
    image's median intensity. Not used in the main matching path -- at the
    ~7-14px template size this task's 10x magnification drop produces, edge
    maps carry almost no signal (empirically verified: raw intensity
    matching outperforms it by a wide margin, see README). Kept available
    for debug visualization of where the algorithm sees structure."""
    median = float(np.median(img))
    lower = int(max(0, (1.0 - sigma) * median))
    upper = int(min(255, (1.0 + sigma) * median))
    return cv2.Canny(img, lower, upper)


# Edge-preserving (bilateral) denoise parameters. A bilateral filter -- unlike
# a plain Gaussian blur or Canny -- suppresses SEM sensor noise while keeping
# the defect-landmark's edge sharp, which matters a great deal once the
# reference is resized down to a ~7-14px template for matching: any
# additional blur at that point erases the only distinguishing feature left.
DENOISE_PARAMS = dict(d=7, sigmaColor=75, sigmaSpace=75)


def preprocess(img: np.ndarray) -> np.ndarray:
    """Preprocessing chain: normalize -> bilateral denoise. Returns a
    float32 intensity map used directly for normalized cross-correlation
    template matching."""
    normalized = normalize_intensity(img)
    denoised = cv2.bilateralFilter(normalized, **DENOISE_PARAMS)
    return denoised.astype(np.float32)


# --------------------------------------------------------------------------
# Multi-scale template matching
# --------------------------------------------------------------------------

def multi_scale_template_match(search_edges: np.ndarray, ref_edges: np.ndarray,
                                scales: np.ndarray = DEFAULT_SCALES) -> tuple:
    """Slide the reference edge-map over the search edge-map at several
    scales and keep the scale that yields the single highest correlation
    peak.

    Returns:
        best_heatmap: 2D correlation-score array (TM_CCOEFF_NORMED) for the
            best-scoring scale.
        best_scale: the scale factor used to resize the reference.
        best_ref_shape: (height, width) of the resized reference at that scale.
    """
    best_score = -np.inf
    best_heatmap: Optional[np.ndarray] = None
    best_scale = 1.0
    best_ref_shape = ref_edges.shape

    h_s, w_s = search_edges.shape
    search_f = search_edges.astype(np.float32)

    for scale in scales:
        h_r = max(8, int(round(ref_edges.shape[0] * scale)))
        w_r = max(8, int(round(ref_edges.shape[1] * scale)))
        if h_r >= h_s or w_r >= w_s:
            continue

        resized_ref = cv2.resize(ref_edges, (w_r, h_r), interpolation=cv2.INTER_AREA)
        result = cv2.matchTemplate(search_f, resized_ref.astype(np.float32), cv2.TM_CCOEFF_NORMED)
        _, max_val, _, _ = cv2.minMaxLoc(result)

        if max_val > best_score:
            best_score = max_val
            best_heatmap = result
            best_scale = float(scale)
            best_ref_shape = (h_r, w_r)

    if best_heatmap is None:
        raise RuntimeError(
            "Template matching failed for all scales - the reference image "
            "may be larger than the search image."
        )

    return best_heatmap, best_scale, best_ref_shape


# --------------------------------------------------------------------------
# Peak detection
# --------------------------------------------------------------------------

def find_peaks(heatmap: np.ndarray, threshold_ratio: float = 0.99,
               neighborhood_size: int = 15) -> list:
    """Find local maxima in the heatmap whose score is within
    `threshold_ratio` of the global maximum. Returns a list of
    (row, col, value) sorted by descending score."""
    max_val = heatmap.max()
    threshold = max_val * threshold_ratio

    local_max_mask = maximum_filter(heatmap, size=neighborhood_size) == heatmap
    above_threshold_mask = heatmap >= threshold
    peak_mask = local_max_mask & above_threshold_mask

    rows, cols = np.where(peak_mask)
    peaks = [(int(r), int(c), float(heatmap[r, c])) for r, c in zip(rows, cols)]
    peaks.sort(key=lambda p: -p[2])
    return peaks


def select_best_peak(peaks: list, search_shape: tuple) -> tuple:
    """Pick the correlation peak to report. If several peaks are near the
    global maximum, prefer the one closest to the search image's center
    (a common navigation-error-recovery heuristic: the microscope stage is
    usually only slightly off-target)."""
    if len(peaks) == 1:
        return peaks[0]

    h, w = search_shape
    center_row, center_col = h / 2.0, w / 2.0
    peaks_by_distance = sorted(
        peaks, key=lambda p: (p[0] - center_row) ** 2 + (p[1] - center_col) ** 2
    )
    return peaks_by_distance[0]


# --------------------------------------------------------------------------
# Visualization
# --------------------------------------------------------------------------

def save_debug_visualization(ref_img: np.ndarray, search_img: np.ndarray, heatmap: np.ndarray,
                              predicted: tuple, output_dir: str, scale: float,
                              gt: Optional[tuple] = None, filename: str = "debug_heatmap.png") -> str:
    """Save a 3-panel figure (reference / search+markers / heatmap) for
    presentation screenshots and debugging."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(ref_img, cmap="gray")
    axes[0].set_title("Reference")
    axes[0].axis("off")

    axes[1].imshow(search_img, cmap="gray")
    axes[1].scatter([predicted[0]], [predicted[1]], c="red", marker="x", s=120, linewidths=2, label="Predicted")
    if gt is not None:
        axes[1].scatter([gt[0]], [gt[1]], facecolors="none", edgecolors="lime", marker="o", s=180, linewidths=2, label="Ground Truth")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].set_title(f"Search (best scale={scale:.2f})")
    axes[1].axis("off")

    im = axes[2].imshow(heatmap, cmap="jet")
    axes[2].set_title("Similarity Heatmap")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    out_path = os.path.join(output_dir, filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# --------------------------------------------------------------------------
# Top-level pipeline
# --------------------------------------------------------------------------

def locate_reference(reference_path: str, search_path: str, scales: np.ndarray = DEFAULT_SCALES,
                      debug: bool = False, output_dir: str = "results",
                      return_debug: bool = False):
    """Run the full classical CV pipeline and return the predicted center
    (x, y) of the reference pattern inside the search image.

    If return_debug=True, also returns a dict with the intermediate
    grayscale images, heatmap, and best scale (useful for evaluate.py so it
    does not need to recompute the pipeline for visualization).
    """
    ref_gray = load_grayscale(reference_path)
    search_gray = load_grayscale(search_path)

    ref_processed = preprocess(ref_gray)
    search_processed = preprocess(search_gray)

    heatmap, best_scale, ref_shape = multi_scale_template_match(search_processed, ref_processed, scales)

    peaks = find_peaks(heatmap)
    if peaks:
        peak_row, peak_col, _ = select_best_peak(peaks, search_gray.shape)
    else:
        # Fallback: no peak passed the threshold test, use the global max directly.
        _, _, _, max_loc = cv2.minMaxLoc(heatmap)
        peak_col, peak_row = max_loc

    h_r, w_r = ref_shape
    center_x = int(round(peak_col + w_r / 2.0))
    center_y = int(round(peak_row + h_r / 2.0))
    center_x = int(np.clip(center_x, 0, search_gray.shape[1] - 1))
    center_y = int(np.clip(center_y, 0, search_gray.shape[0] - 1))

    if debug:
        save_debug_visualization(ref_gray, search_gray, heatmap, (center_x, center_y), output_dir, best_scale)

    if return_debug:
        debug_info = {
            "heatmap": heatmap,
            "scale": best_scale,
            "ref_gray": ref_gray,
            "search_gray": search_gray,
        }
        return center_x, center_y, debug_info

    return center_x, center_y


# --------------------------------------------------------------------------
# CLI entry point
# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Locate a reference pattern inside a search image using "
                     "a classical (non-deep-learning) computer vision pipeline."
    )
    parser.add_argument("reference", help="Path to the reference (template) image.")
    parser.add_argument("search", help="Path to the search image.")
    parser.add_argument("--debug", action="store_true",
                         help="Save a heatmap/visualization figure to --output_dir.")
    parser.add_argument("--output_dir", default="results",
                         help="Directory to save debug visualizations into.")
    args = parser.parse_args()

    center_x, center_y = locate_reference(
        args.reference, args.search, debug=args.debug, output_dir=args.output_dir
    )
    print(f"{center_x} {center_y}")


if __name__ == "__main__":
    main()
