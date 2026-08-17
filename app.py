"""
app.py

Optional interactive web UI for the Drift-Sense classical CV pipeline.

This is a thin wrapper around inference.py's locate_reference() -- the exact
same pipeline used by the CLI and evaluate.py -- behind a point-and-click
interface for demos: upload a reference + search image (or pick a sample
from the generated dataset) and see the predicted location overlaid on the
search image plus the similarity heatmap.

Not part of the required classical-CV deliverable (dataset_generator.py /
inference.py / evaluate.py) -- those remain fully functional standalone CLI
tools with no dependency on this file. This exists purely to make the
pipeline easier to demo and screenshot.

Usage:
    pip install -r requirements-ui.txt
    streamlit run app.py
"""

from __future__ import annotations

import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from inference import locate_reference

DATASET_DIR = "dataset"
METADATA_PATH = os.path.join(DATASET_DIR, "metadata.csv")

st.set_page_config(page_title="Drift-Sense", layout="wide")
st.title("Drift-Sense: Navigation-Error Recovery")
st.caption("Classical CV pipeline: bilateral-filtered intensity + multi-scale template matching. No deep learning.")


def save_upload_to_tempfile(uploaded_file) -> str:
    """Persist a Streamlit UploadedFile to disk so inference.py's
    path-based functions can read it."""
    suffix = os.path.splitext(uploaded_file.name)[1] or ".png"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(uploaded_file.getbuffer())
    tmp.close()
    return tmp.name


def render_result(ref_path: str, search_path: str, gt: tuple | None = None) -> None:
    """Run the pipeline and display the predicted center, optional
    ground-truth comparison, and the reference/search/heatmap panel."""
    with st.spinner("Running classical CV pipeline..."):
        center_x, center_y, dbg = locate_reference(ref_path, search_path, return_debug=True)

    col1, col2 = st.columns(2)
    col1.metric("Predicted center", f"({center_x}, {center_y})")
    if gt is not None:
        error = float(np.hypot(center_x - gt[0], center_y - gt[1]))
        col2.metric("Ground truth", f"({gt[0]}, {gt[1]})", delta=f"{error:.1f} px error", delta_color="inverse")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(dbg["ref_gray"], cmap="gray")
    axes[0].set_title("Reference")
    axes[0].axis("off")

    axes[1].imshow(dbg["search_gray"], cmap="gray")
    axes[1].scatter([center_x], [center_y], c="red", marker="x", s=140, linewidths=2, label="Predicted")
    if gt is not None:
        axes[1].scatter([gt[0]], [gt[1]], facecolors="none", edgecolors="lime",
                         marker="o", s=200, linewidths=2, label="Ground Truth")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[1].set_title(f"Search (best scale={dbg['scale']:.2f})")
    axes[1].axis("off")

    im = axes[2].imshow(dbg["heatmap"], cmap="jet")
    axes[2].set_title("Similarity Heatmap")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


tab_upload, tab_dataset = st.tabs(["Upload your own images", "Try a generated sample"])

with tab_upload:
    st.write("Upload a reference (~100x100 px) and a search (1000x1000 px) image.")
    ref_file = st.file_uploader("Reference image", type=["png", "jpg", "jpeg", "bmp"], key="ref_upload")
    search_file = st.file_uploader("Search image", type=["png", "jpg", "jpeg", "bmp"], key="search_upload")

    if ref_file and search_file:
        if st.button("Locate reference", key="locate_upload"):
            ref_path = save_upload_to_tempfile(ref_file)
            search_path = save_upload_to_tempfile(search_file)
            render_result(ref_path, search_path)

with tab_dataset:
    if not os.path.exists(METADATA_PATH):
        st.warning(f"No dataset found at '{METADATA_PATH}'. Run `python dataset_generator.py` first.")
    else:
        df = pd.read_csv(METADATA_PATH)
        sample_id = st.selectbox("Sample", df["sample_id"].tolist())
        row = df[df["sample_id"] == sample_id].iloc[0]
        ref_path = os.path.join(DATASET_DIR, row["reference_path"])
        search_path = os.path.join(DATASET_DIR, row["search_path"])
        gt = (int(row["center_x"]), int(row["center_y"]))

        st.image(ref_path, caption="Reference (preview)", width=150)

        if st.button("Locate reference", key="locate_dataset"):
            render_result(ref_path, search_path, gt=gt)
