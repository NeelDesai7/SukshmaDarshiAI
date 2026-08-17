"""
dataset_generator.py

Standalone synthetic dataset generator for the Drift-Sense wafer-inspection
navigation-error-recovery task.

Physical model
--------------
A real inspection tool captures the Reference Image at high magnification
(1 pixel == 1 physical unit of the die) and the Search Image at 10x LOWER
magnification (1 pixel == 10 physical units), i.e. the same physical field
of view is imaged onto the same pixel budget but spanning a 10x larger area.
The reference pattern therefore appears shrunk ~10x inside the search image.

Rather than rasterizing a giant high-resolution canvas and downsampling it
(expensive and prone to aliasing), the die pattern is defined as a smooth,
continuous, physical-coordinate intensity function and evaluated directly
at whichever pixel grid/resolution is needed. This makes the reference and
search renders exactly consistent at any zoom level, naturally anti-aliases
sub-pixel-fine structure (a real consequence of low-magnification imaging),
and needs no large intermediate arrays.

For every sample this script:
  1. Samples random DRAM-style (periodic word-lines/bit-lines + via dots) or
     FinFET-style (dense parallel fins + sparse horizontal gate bars)
     pattern parameters in physical units.
  2. Picks a random ground-truth physical location and renders the
     ~100x100 reference image at native (1x) resolution around it.
  3. Renders the full search image at 10x lower resolution (1000x1000,
     covering a 10,000x10,000-physical-unit field of view), so the
     reference pattern appears shrunk ~10x somewhere inside.
  4. Applies independent SEM-style augmentation (rotation, scale, blur,
     noise, brightness, edge-brightening) to each image separately, with
     the search image receiving stronger noise/blur than the reference.
  5. Saves both images plus the ground-truth (center_x, center_y) -- in
     search-image pixel coordinates -- to metadata.csv.

Usage:
    python dataset_generator.py --num_samples 100 --output_dir dataset --seed 42 --architecture dram
"""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import dataclass

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

SEARCH_SIZE = 1000                     # search image is always exactly 1000x1000
REF_SIZE = 100                         # reference image is ~100x100
ZOOM_FACTOR = 10                       # search image is captured at 10x lower
                                        # magnification than the reference
PHYSICAL_FOV = SEARCH_SIZE * ZOOM_FACTOR  # 10,000 physical units per side

REF_PATCH_MARGIN = 40                  # extra physical units kept around the
                                        # reference patch so rotation doesn't
                                        # leave gaps after cropping down
REF_EXTRACT_SIZE = REF_SIZE + REF_PATCH_MARGIN     # 140 physical units
CENTER_MARGIN = REF_EXTRACT_SIZE + 20  # keep sampled centers away from the
                                        # physical canvas border

DRAM_BLOCK_SIZE = 100  # DRAM "bank" tile size in physical units; kept smaller
                        # than REF_EXTRACT_SIZE so every reference/search crop
                        # straddles at least one randomly re-phased boundary,
                        # breaking the otherwise-total periodic ambiguity
                        # (real DRAM dies are similarly organized into
                        # distinct banks/mats rather than one uniform array)


# --------------------------------------------------------------------------
# Smooth analytic pattern primitives
# --------------------------------------------------------------------------
# These evaluate the die pattern as a continuous function of physical (x, y)
# coordinates, so the exact same "die" can be rendered at native resolution
# (reference) or at 10x lower resolution (search) with perfect consistency.

def periodic_distance(coord: np.ndarray, pitch: float, phase: np.ndarray) -> np.ndarray:
    """Distance from each physical coordinate to the nearest gridline at
    phase + k*pitch, folded into [0, pitch/2]."""
    d = np.mod(coord - phase, pitch)
    return np.minimum(d, pitch - d)


def smooth_edge(distance: np.ndarray, half_width: float, softness: float) -> np.ndarray:
    """Smooth 0..1 falloff: ~1 when `distance` is within `half_width` of a
    feature's center, ~0 beyond it, blurred over `softness` physical units.
    Using a logistic falloff (instead of a hard threshold) means features
    narrower than one output pixel still render as a dim, anti-aliased
    smudge rather than vanishing -- exactly what happens when a fine periodic
    structure is imaged at much lower magnification."""
    exponent = np.clip((distance - half_width) / max(softness, 1e-3), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(exponent))


def physical_grid(size_px: int, origin: tuple, px_scale: float) -> tuple:
    """Physical (x, y) coordinate of every pixel in a size_px x size_px
    output image, given the physical coordinate of pixel (0, 0) and how
    many physical units one output pixel spans."""
    rows, cols = np.mgrid[0:size_px, 0:size_px]
    x_phys = origin[0] + cols.astype(np.float32) * px_scale
    y_phys = origin[1] + rows.astype(np.float32) * px_scale
    return x_phys, y_phys


# --------------------------------------------------------------------------
# DRAM-style pattern
# --------------------------------------------------------------------------

@dataclass
class DramParams:
    """Randomized DRAM word-line/bit-line/via parameters, in physical units."""
    pitch: float
    line_width: float
    dot_radius: float
    bg_val: float
    fg_val: float
    dot_val: float


def sample_dram_params(rng: np.random.Generator) -> DramParams:
    # Pitch is chosen so that after the mandatory 10x magnification drop the
    # search image still shows resolvable (if dense) periodic texture rather
    # than aliasing into invisible sub-pixel noise -- a real SEM tool's pixel
    # size is likewise chosen to keep the die's periodic features sampled
    # above Nyquist even at low magnification (see CITATIONS.md).
    pitch = float(rng.uniform(80, 130))
    return DramParams(
        pitch=pitch,
        line_width=pitch * float(rng.uniform(0.12, 0.16)),
        dot_radius=pitch * float(rng.uniform(0.13, 0.18)),
        bg_val=float(rng.uniform(60, 100)),
        fg_val=float(rng.uniform(150, 200)),
        dot_val=float(rng.uniform(210, 250)),
    )


def render_dram(size_px: int, origin: tuple, px_scale: float, params: DramParams,
                 block_phase_x: np.ndarray, block_phase_y: np.ndarray) -> np.ndarray:
    """Render the DRAM pattern (banked word-lines/bit-lines + via dots) onto
    a size_px x size_px image. `block_phase_x/y` give each DRAM_BLOCK_SIZE
    physical-unit "bank" its own independent phase offset, so the pattern is
    periodic only locally -- like real DRAM banks/mats -- rather than
    ambiguously periodic across the whole die."""
    x_phys, y_phys = physical_grid(size_px, origin, px_scale)
    softness = max(px_scale * 0.5, 0.4)

    block_x = np.clip((x_phys // DRAM_BLOCK_SIZE).astype(int), 0, len(block_phase_x) - 1)
    block_y = np.clip((y_phys // DRAM_BLOCK_SIZE).astype(int), 0, len(block_phase_y) - 1)
    phase_x = block_phase_x[block_x]
    phase_y = block_phase_y[block_y]

    dx = periodic_distance(x_phys, params.pitch, phase_x)
    dy = periodic_distance(y_phys, params.pitch, phase_y)

    line_boost = np.maximum(
        smooth_edge(dx, params.line_width / 2, softness),
        smooth_edge(dy, params.line_width / 2, softness),
    )
    canvas = params.bg_val + (params.fg_val - params.bg_val) * line_boost

    dot_dist = np.hypot(dx, dy)
    dot_boost = smooth_edge(dot_dist, params.dot_radius, softness)
    canvas = canvas * (1 - dot_boost) + params.dot_val * dot_boost

    return canvas


def sample_dram_block_phases(rng: np.random.Generator) -> tuple:
    n_blocks = int(np.ceil(PHYSICAL_FOV / DRAM_BLOCK_SIZE)) + 1
    return (rng.uniform(0, 1e6, n_blocks).astype(np.float32),
            rng.uniform(0, 1e6, n_blocks).astype(np.float32))


# --------------------------------------------------------------------------
# FinFET-style pattern
# --------------------------------------------------------------------------

@dataclass
class FinfetParams:
    """Randomized FinFET fin/gate parameters, in physical units."""
    fin_pitch: float
    fin_width: float
    fin_phase: float
    bg_val: float
    fg_val: float
    gate_val: float


def sample_finfet_params(rng: np.random.Generator) -> FinfetParams:
    # See sample_dram_params for why pitch is scaled up from a "native
    # SEM pitch" value: it must survive the mandatory 10x downsample.
    fin_pitch = float(rng.uniform(40, 70))
    return FinfetParams(
        fin_pitch=fin_pitch,
        fin_width=fin_pitch * float(rng.uniform(0.15, 0.22)),
        fin_phase=float(rng.uniform(0, 1e6)),
        bg_val=float(rng.uniform(50, 90)),
        fg_val=float(rng.uniform(160, 210)),
        gate_val=float(rng.uniform(210, 250)),
    )


def render_finfet(size_px: int, origin: tuple, px_scale: float, params: FinfetParams,
                   gate_bars: list) -> np.ndarray:
    """Render dense parallel vertical fins (globally periodic -- fins alone
    give no vertical or unique horizontal signal) plus a handful of sparse,
    non-periodic horizontal gate bars. Because the gate bars are the only
    non-periodic feature, they are what actually pins down a unique
    location -- exactly matching the real device's structure, where the
    gate crossing is the identifiable landmark."""
    x_phys, y_phys = physical_grid(size_px, origin, px_scale)
    softness = max(px_scale * 0.5, 0.4)

    dx = periodic_distance(x_phys, params.fin_pitch, np.float32(params.fin_phase))
    fin_boost = smooth_edge(dx, params.fin_width / 2, softness)
    canvas = params.bg_val + (params.fg_val - params.bg_val) * fin_boost

    for x0, x1, y_center, thickness, value in gate_bars:
        outside_x = np.maximum(x0 - x_phys, x_phys - x1)
        within_x = smooth_edge(outside_x, 0.0, softness)
        within_y = smooth_edge(np.abs(y_phys - y_center), thickness / 2, softness)
        bar_boost = within_x * within_y
        canvas = canvas * (1 - bar_boost) + value * bar_boost

    return canvas


def sample_gate_bars(true_center: tuple, rng: np.random.Generator) -> list:
    """One guaranteed gate bar crossing near the true reference location
    (so the reference always contains a uniquely-identifying feature), plus
    a few sparse decoys elsewhere on the die for realism."""
    cx0, cy0 = true_center
    bars = []

    length = float(rng.uniform(70, 130))
    thickness = float(rng.uniform(15, 25))
    bars.append((cx0 - length / 2, cx0 + length / 2, cy0 + float(rng.uniform(-15, 15)),
                 thickness, float(rng.uniform(210, 250))))

    num_decoys = int(rng.integers(2, 5))
    for _ in range(num_decoys):
        dx = float(rng.uniform(0, PHYSICAL_FOV))
        dy = float(rng.uniform(0, PHYSICAL_FOV))
        dlength = float(rng.uniform(70, 130))
        dthickness = float(rng.uniform(15, 25))
        bars.append((dx - dlength / 2, dx + dlength / 2, dy, dthickness, float(rng.uniform(210, 250))))

    return bars


# --------------------------------------------------------------------------
# Sparse defect landmarks (DRAM only -- FinFET already gets uniqueness from
# its sparse gate bars)
# --------------------------------------------------------------------------

def sample_landmarks(true_center: tuple, rng: np.random.Generator) -> list:
    """One guaranteed defect landmark near the true reference location
    (bright/dark blob, like a particle or CD defect), plus a few sparse
    decoys elsewhere. Physical radius is chosen large enough to survive the
    10x downsample into the search image."""
    cx0, cy0 = true_center
    landmarks = []

    lx = cx0 + float(rng.uniform(-15, 15))
    ly = cy0 + float(rng.uniform(-15, 15))
    radius = float(rng.uniform(35, 55))
    value = float(rng.choice([rng.uniform(0, 25), rng.uniform(230, 255)]))
    landmarks.append((lx, ly, radius, value))

    num_decoys = int(rng.integers(3, 7))
    for _ in range(num_decoys):
        dx = float(rng.uniform(0, PHYSICAL_FOV))
        dy = float(rng.uniform(0, PHYSICAL_FOV))
        dr = float(rng.uniform(10, 20))
        dv = float(rng.choice([rng.uniform(0, 25), rng.uniform(230, 255)]))
        landmarks.append((dx, dy, dr, dv))

    return landmarks


def apply_landmarks(canvas: np.ndarray, size_px: int, origin: tuple, px_scale: float,
                     landmarks: list) -> np.ndarray:
    x_phys, y_phys = physical_grid(size_px, origin, px_scale)
    softness = max(px_scale * 0.5, 0.4)
    for lx, ly, radius, value in landmarks:
        dist = np.hypot(x_phys - lx, y_phys - ly)
        boost = smooth_edge(dist, radius, softness)
        canvas = canvas * (1 - boost) + value * boost
    return canvas


# --------------------------------------------------------------------------
# SEM-style augmentations (operate on already-rendered pixel arrays)
# --------------------------------------------------------------------------

def apply_blur(image: np.ndarray, ksize: int, sigma: float) -> np.ndarray:
    """Gaussian blur; ksize is forced to the nearest odd value."""
    k = ksize if ksize % 2 == 1 else ksize + 1
    return cv2.GaussianBlur(image.astype(np.float32), (k, k), sigmaX=sigma)


def add_gaussian_noise(image: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Add independent per-pixel Gaussian noise (shot-noise-like sensor
    model; see CITATIONS.md)."""
    noise = rng.normal(0.0, sigma, image.shape).astype(np.float32)
    return image.astype(np.float32) + noise


def apply_brightness_contrast(image: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    """Apply a linear brightness/contrast jitter: out = image * contrast + brightness."""
    return image.astype(np.float32) * contrast + brightness


def sem_edge_brighten(image: np.ndarray, alpha: float) -> np.ndarray:
    """Mimic the SEM 'edge charging' effect where edges appear brighter than
    flat regions (secondary-electron edge effect; see CITATIONS.md), by
    adding a fraction of the gradient magnitude back onto the image."""
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    max_mag = mag.max()
    if max_mag > 1e-6:
        mag = mag / max_mag
    return image.astype(np.float32) + alpha * 255.0 * mag


def random_affine(image: np.ndarray, angle_range: tuple, scale_range: tuple,
                   rng: np.random.Generator) -> tuple:
    """Apply a small random rotation + scale about the image center,
    modeling residual stage/imaging jitter on top of the deterministic 10x
    zoom relationship. Uses reflective borders so no black padding is
    introduced. Returns (warped_image, 2x3_affine_matrix)."""
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    angle = float(rng.uniform(*angle_range))
    scale = float(rng.uniform(*scale_range))
    matrix = cv2.getRotationMatrix2D(center, angle, scale)
    warped = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT101)
    return warped, matrix


def transform_point(matrix: np.ndarray, x: float, y: float) -> tuple:
    """Apply a 2x3 affine matrix to a single (x, y) point."""
    vec = np.array([x, y, 1.0])
    tx, ty = matrix @ vec
    return float(tx), float(ty)


# --------------------------------------------------------------------------
# Sample generation
# --------------------------------------------------------------------------

def generate_sample(idx: int, base_seed: int, architecture: str) -> tuple:
    """Generate one (reference, search, center_x, center_y) sample.
    `architecture` is 'dram' or 'finfet' ('random' picks one per sample)."""
    rng = np.random.default_rng(base_seed + idx)

    style = architecture
    if style == "random":
        style = str(rng.choice(["dram", "finfet"]))

    # Ground-truth physical location, uniformly placed (with margin) across
    # the whole die -- not biased toward the search image's center, so the
    # self-evaluation honestly reflects difficulty anywhere in frame.
    cx0 = float(rng.uniform(CENTER_MARGIN, PHYSICAL_FOV - CENTER_MARGIN))
    cy0 = float(rng.uniform(CENTER_MARGIN, PHYSICAL_FOV - CENTER_MARGIN))

    if style == "dram":
        params = sample_dram_params(rng)
        block_phase_x, block_phase_y = sample_dram_block_phases(rng)
        landmarks = sample_landmarks((cx0, cy0), rng)

        def render(size_px: int, origin: tuple, px_scale: float) -> np.ndarray:
            layer = render_dram(size_px, origin, px_scale, params, block_phase_x, block_phase_y)
            return apply_landmarks(layer, size_px, origin, px_scale, landmarks)
    else:
        params = sample_finfet_params(rng)
        gate_bars = sample_gate_bars((cx0, cy0), rng)

        def render(size_px: int, origin: tuple, px_scale: float) -> np.ndarray:
            return render_finfet(size_px, origin, px_scale, params, gate_bars)

    # ---------------- reference image: native resolution (1 px = 1 physical unit) ----------------
    ref_origin = (cx0 - REF_EXTRACT_SIZE / 2, cy0 - REF_EXTRACT_SIZE / 2)
    ref_patch = render(REF_EXTRACT_SIZE, ref_origin, px_scale=1.0)
    ref_patch, _ = random_affine(ref_patch, angle_range=(-3, 3), scale_range=(0.95, 1.05), rng=rng)

    off = (REF_EXTRACT_SIZE - REF_SIZE) // 2
    ref_img = ref_patch[off:off + REF_SIZE, off:off + REF_SIZE]

    ref_img = apply_blur(ref_img, ksize=3, sigma=0.6)
    ref_img = add_gaussian_noise(ref_img, sigma=float(rng.uniform(3, 6)), rng=rng)
    ref_img = apply_brightness_contrast(ref_img, brightness=float(rng.uniform(-10, 10)),
                                         contrast=float(rng.uniform(0.95, 1.05)))
    ref_img = sem_edge_brighten(ref_img, alpha=float(rng.uniform(0.10, 0.20)))
    ref_img = np.clip(ref_img, 0, 255).astype(np.uint8)

    # ---------------- search image: 10x lower resolution (1 px = ZOOM_FACTOR physical units) ----------------
    search_img = render(SEARCH_SIZE, (0.0, 0.0), px_scale=float(ZOOM_FACTOR))
    search_img, matrix = random_affine(search_img, angle_range=(-2, 2), scale_range=(0.97, 1.03), rng=rng)
    tx, ty = transform_point(matrix, cx0 / ZOOM_FACTOR, cy0 / ZOOM_FACTOR)

    search_img = apply_blur(search_img, ksize=5, sigma=1.4)
    search_img = add_gaussian_noise(search_img, sigma=float(rng.uniform(8, 14)), rng=rng)
    search_img = apply_brightness_contrast(search_img, brightness=float(rng.uniform(-15, 15)),
                                            contrast=float(rng.uniform(0.9, 1.1)))
    search_img = sem_edge_brighten(search_img, alpha=float(rng.uniform(0.15, 0.30)))
    search_img = np.clip(search_img, 0, 255).astype(np.uint8)

    center_x = int(np.clip(round(tx), 0, SEARCH_SIZE - 1))
    center_y = int(np.clip(round(ty), 0, SEARCH_SIZE - 1))

    return ref_img, search_img, center_x, center_y, style


# --------------------------------------------------------------------------
# CLI entry point
# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic DRAM-style or FinFET-style wafer-inspection "
                     "dataset for the Drift-Sense navigation-error-recovery task."
    )
    parser.add_argument("--num_samples", type=int, default=100,
                         help="Number of reference/search image pairs to generate.")
    parser.add_argument("--output_dir", type=str, default="dataset",
                         help="Directory to write images and metadata.csv into.")
    parser.add_argument("--seed", type=int, default=42,
                         help="Random seed for reproducibility.")
    parser.add_argument("--architecture", type=str, default="dram",
                         choices=["dram", "finfet", "random"],
                         help="Die architecture style. 'random' picks dram or finfet "
                              "independently for each sample.")
    args = parser.parse_args()

    ref_dir = os.path.join(args.output_dir, "reference")
    search_dir = os.path.join(args.output_dir, "search")
    os.makedirs(ref_dir, exist_ok=True)
    os.makedirs(search_dir, exist_ok=True)

    metadata_path = os.path.join(args.output_dir, "metadata.csv")
    with open(metadata_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sample_id", "architecture", "reference_path", "search_path", "center_x", "center_y"])

        for idx in range(args.num_samples):
            ref_img, search_img, cx, cy, style = generate_sample(idx, args.seed, args.architecture)

            ref_name = f"ref_{idx:04d}.png"
            search_name = f"search_{idx:04d}.png"
            cv2.imwrite(os.path.join(ref_dir, ref_name), ref_img)
            cv2.imwrite(os.path.join(search_dir, search_name), search_img)

            writer.writerow([idx, style, f"reference/{ref_name}", f"search/{search_name}", cx, cy])

            if (idx + 1) % max(1, args.num_samples // 10) == 0 or idx == args.num_samples - 1:
                print(f"Generated {idx + 1}/{args.num_samples} samples")

    print(f"\nDone. {args.num_samples} samples written to '{args.output_dir}' "
          f"(metadata: {metadata_path})")


if __name__ == "__main__":
    main()
