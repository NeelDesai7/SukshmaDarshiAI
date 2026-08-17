# Citations & Supporting References

This document justifies every noise model, augmentation, and structural
parameter used in `dataset_generator.py` and the matching-algorithm choices
in `inference.py`, per the submission's citation requirement. References are
grouped by the design decision they justify.

## 1. Independent per-image sensor noise

**Choice:** Reference and search images each receive their own independently
sampled additive Gaussian noise (`add_gaussian_noise` in
`dataset_generator.py`), never reused between the two images, with the
search image using a higher noise sigma than the reference.

- Foi, A., Trimeche, M., Katkovnik, V., & Egiazarian, K. (2008). "Practical
  Poissonian-Gaussian noise modeling and fitting for single-image raw-data."
  *IEEE Transactions on Image Processing*, 17(10), 1737-1754. — establishes
  that CCD/CMOS-class imaging sensors (the electron-detector readout chain in
  an SEM is analogous) are well modeled by an approximately Gaussian noise
  component once signal-dependent shot noise is variance-stabilized; each
  physical exposure is an independent random draw.
- Reimer, L. (1998). *Scanning Electron Microscopy: Physics of Image
  Formation and Microanalysis* (2nd ed.). Springer. — describes the SEM
  image-formation chain (electron counting statistics at the detector) as
  the dominant noise source, which is independent between any two separate
  acquisitions of the same or different fields of view.
- Goldstein, J., Newbury, D., Michael, J., Ritchie, N., Scott, J.H.J., & Joy,
  D. (2018). *Scanning Electron Microscopy and X-Ray Microanalysis* (4th
  ed.). Springer. — standard reference confirming that repeated SEM captures
  of the same site are independent statistical samples, motivating separate
  noise draws for the reference and search acquisitions rather than reusing
  one noise pattern.

## 2. SEM edge-brightening effect

**Choice:** `sem_edge_brighten` adds a fraction of the local gradient
magnitude back onto each image, brightening edges relative to flat regions.

- Reimer, L. (1998). *Scanning Electron Microscopy: Physics of Image
  Formation and Microanalysis* (2nd ed.). Springer. — explains the
  "edge effect": secondary electrons generated near a topographic edge or
  feature boundary have a higher escape probability than those generated on
  a flat surface, producing the characteristic bright edge halo seen in real
  SEM micrographs.
- Goldstein, J., et al. (2018). *Scanning Electron Microscopy and X-Ray
  Microanalysis* (4th ed.). Springer. — Chapter on image formation
  quantifies how secondary-electron yield rises with local surface tilt/
  curvature, which is highest exactly at edges and corners of a patterned
  structure such as a via or fin sidewall.
- Joy, D. C. (1995). *Monte Carlo Modeling for Electron Microscopy and
  Microanalysis*. Oxford University Press. — Monte Carlo electron-scattering
  simulations used throughout the SEM literature to quantitatively reproduce
  the edge-brightening effect from first principles.

## 3. Gaussian blur (independent per image, stronger on search)

**Choice:** Each image is independently blurred (`apply_blur`), modeling the
finite electron beam probe diameter / detector point-spread function, with a
larger blur applied to the search image (consistent with the lower
magnification / faster scan typically used for a wide field-of-view capture).

- Reimer, L. (1998). *Scanning Electron Microscopy: Physics of Image
  Formation and Microanalysis* (2nd ed.). Springer. — models the finite
  electron probe diameter as a convolution (point-spread function) applied
  to the ideal specimen signal, which is well approximated by a Gaussian
  kernel for a well-focused beam.
- Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th
  ed.). Pearson. — standard reference for modeling an imaging system's
  optical/detector blur as Gaussian convolution, used broadly across
  microscopy and machine-vision pipelines.

## 4. Small independent rotation & scale jitter

**Choice:** Each image independently receives a small random rotation
(±2-3°) and scale perturbation (±3-5%) on top of the deterministic 10x
magnification relationship, modeling residual stage/imaging variability
between the two acquisitions.

- Brown, L. G. (1992). "A survey of image registration techniques." *ACM
  Computing Surveys*, 24(4), 325-376. — surveys why any two independent
  image acquisitions of a nominally identical scene differ by a small
  residual rotation/scale/translation from stage positioning and mechanical
  tolerance, motivating registration algorithms robust to exactly this kind
  of perturbation.
- Reimer, L. (1998). *Scanning Electron Microscopy: Physics of Image
  Formation and Microanalysis* (2nd ed.). Springer. — discusses scan-coil
  calibration drift and specimen-stage tilt/rotation as realistic sources of
  small geometric distortion between successive SEM acquisitions of the
  same site.

## 5. DRAM-style periodic array (word-lines, bit-lines, via/contact dots)

**Choice:** The DRAM architecture renders periodic horizontal/vertical lines
with a via/contact dot at every intersection, organized into independently
phase-shifted "bank" tiles rather than one globally uniform grid.

- Prince, B. (1991). *Semiconductor Memories: A Handbook of Design,
  Manufacture, and Application* (2nd ed.). Wiley. — describes the DRAM cell
  array as a periodic crossbar of word-lines and bit-lines with a storage
  contact at each intersection, the structural basis for this pattern.
- Itoh, K. (2001). *VLSI Memory Chip Design*. Springer. — details how DRAM
  arrays are physically partitioned into distinct banks/mats, each
  independently addressed and laid out, motivating the "bank"-structured
  (per-tile phase offset) canvas instead of one seamless periodic grid.
- Jacob, B., Ng, S. W., & Wang, D. T. (2007). *Memory Systems: Cache, DRAM,
  Disk*. Morgan Kaufmann. — further documents the hierarchical bank/mat
  organization of DRAM arrays referenced in the dataset generator's
  block-tiled rendering.

## 6. FinFET-style pattern (parallel fins + gate bars)

**Choice:** The FinFET architecture renders dense parallel vertical fin
lines crossed by sparse horizontal gate bars.

- Hisamoto, D., Lee, W-C., Kedzierski, J., et al. (1998). "A folded-channel
  MOSFET for deep-sub-tenth micron era." *IEDM Technical Digest*,
  1032-1034. — the original FinFET device paper, establishing the dense
  parallel fin structure crossed by a gate.
- Colinge, J. P. (Ed.) (2008). *FinFETs and Other Multi-Gate Transistors*.
  Springer. — standard textbook reference for FinFET array layout: closely
  pitched parallel fins with gate structures crossing perpendicular to them,
  the basis for this pattern's geometry.

## 7. Classical CV pipeline components (`inference.py`)

**Choice:** CLAHE contrast enhancement, Canny edge extraction, and
normalized cross-correlation multi-scale template matching.

- Zuiderveld, K. (1994). "Contrast Limited Adaptive Histogram Equalization."
  In *Graphics Gems IV*, Academic Press Professional, 474-485. — the
  original CLAHE algorithm used for local contrast enhancement under uneven
  SEM illumination.
- Canny, J. (1986). "A Computational Approach to Edge Detection." *IEEE
  Transactions on Pattern Analysis and Machine Intelligence*, PAMI-8(6),
  679-698. — the foundational edge-detection algorithm used in the
  preprocessing pipeline.
- Lewis, J. P. (1995). "Fast Normalized Cross-Correlation." *Vision
  Interface*, 120-123. — the normalized cross-correlation formulation
  (`cv2.matchTemplate`'s `TM_CCOEFF_NORMED`) used for multi-scale template
  matching against the edge-response heatmap.
