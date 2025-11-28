# app/demo_streamlit.py
import os
import sys
import json
import time
from typing import Tuple, Optional, Dict, Any

import numpy as np
import cv2
import torch
import streamlit as st
import requests  # <-- UUSI IMPORT

# Make project modules importable when running `streamlit run app/demo_streamlit.py`
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.models.unet import UNet
from src.data import resolve_mask_name  # for GT mask path resolution


# -----------------------------
# Configuration
# -----------------------------
TITLE = "Liver Segmentation (U-Net)"

# MALLIPAINO TALLENTUU TÄHÄN NIMEEN
MODEL_PATH = "best.pt"

MODEL_URL = "https://www.dropbox.com/scl/fi/4q7640pi29b59g9b75unu/best.pt?rlkey=zvqsvlhgnjlq9tko2d0wbbj1f&st=gtg1m7q7&dl=1"


INFER_SIZE = (512, 512)  # (W, H) used for inference
MAX_UPLOAD_MB = 10
EXAMPLE_IMAGES = [
    "data/Images/000.png",
    "data/Images/100.png",
    "data/Images/399.png",
]


# -----------------------------
# Utility functions
# -----------------------------
def ensure_model_weights() -> str:
    """
    Varmistaa, että mallipainot ovat olemassa (MODEL_PATH).
    Jos eivät ole, lataa ne MODEL_URL:sta Renderiä varten.
    """
    if os.path.exists(MODEL_PATH):
        return MODEL_PATH

    if not MODEL_URL:
        raise RuntimeError(
            "Model file not found and MODEL_URL is empty. "
            "Set MODEL_URL or place the weights at MODEL_PATH."
        )

    print(f"Downloading model weights from {MODEL_URL} ...")

    # Download stream
    with requests.get(MODEL_URL, stream=True) as r:
        r.raise_for_status()
        with open(MODEL_PATH, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)

    print(f"Model saved to {MODEL_PATH}")
    return MODEL_PATH


def _ensure_gray(img_bgr: np.ndarray) -> np.ndarray:
    if img_bgr is None:
        raise ValueError("Empty image.")
    if len(img_bgr.shape) == 2:
        return img_bgr
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


def preprocess(image_bgr: np.ndarray, size: Tuple[int, int]) -> Tuple[np.ndarray, torch.Tensor]:
    gray = _ensure_gray(image_bgr)
    resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)
    ten = torch.from_numpy(resized.astype(np.float32) / 255.0).unsqueeze(0).unsqueeze(0)
    return resized, ten


def overlay_mask(gray: np.ndarray, mask_u8: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    color = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    lay = color.copy()
    lay[mask_u8 > 0] = (0, 0, 255)
    return cv2.addWeighted(lay, alpha, color, 1 - alpha, 0)


def postprocess_mask(bin01: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(bin01, cv2.MORPH_CLOSE, kernel)
    num, labels = cv2.connectedComponents(closed)
    if num <= 1:
        return closed
    areas = [(labels == i).sum() for i in range(1, num)]
    keep = 1 + int(np.argmax(areas))
    return (labels == keep).astype(np.uint8)


def binarize_gray_mask(msk_gray: np.ndarray, thr: int = 127) -> np.ndarray:
    return (msk_gray > thr).astype(np.uint8)


def iou_pa(pred01: np.ndarray, gt01: np.ndarray, eps: float = 1e-7) -> Tuple[float, float]:
    inter = np.logical_and(pred01 > 0, gt01 > 0).sum()
    union = np.logical_or(pred01 > 0, gt01 > 0).sum()
    iou = (inter + eps) / (union + eps)
    pa = (pred01 == gt01).mean()
    return float(iou), float(pa)


def three_panel(orig_gray: np.ndarray, gt01: np.ndarray, pred01: np.ndarray) -> np.ndarray:
    vis_orig = cv2.cvtColor(orig_gray, cv2.COLOR_GRAY2BGR)
    vis_gt = overlay_mask(orig_gray, (gt01 * 255).astype(np.uint8), alpha=0.45)
    vis_pred = overlay_mask(orig_gray, (pred01 * 255).astype(np.uint8), alpha=0.45)
    return np.concatenate([vis_orig, vis_gt, vis_pred], axis=1)


@torch.no_grad()
def forward_logits(model: torch.nn.Module, x: torch.Tensor, device: torch.device) -> torch.Tensor:
    model.eval()
    return model(x.to(device))


@torch.no_grad()
def tta_logits(model: torch.nn.Module, x: torch.Tensor, device: torch.device) -> torch.Tensor:
    outs = []
    outs.append(model(x.to(device)))
    outs.append(model(torch.flip(x, dims=[-1]).to(device)))
    outs.append(model(torch.flip(x, dims=[-2]).to(device)))
    outs.append(model(torch.flip(x, dims=[-2, -1]).to(device)))

    outs[1] = torch.flip(outs[1], dims=[-1])
    outs[2] = torch.flip(outs[2], dims=[-2])
    outs[3] = torch.flip(outs[3], dims=[-2, -1])
    return sum(outs) / len(outs)


@torch.no_grad()
def tta_uncertainty(model: torch.nn.Module, x: torch.Tensor, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    preds = []
    for dims in [None, [-1], [-2], [-2, -1]]:
        x_aug = torch.flip(x, dims=dims) if dims else x
        logits = model(x_aug.to(device))
        prob = torch.sigmoid(logits)
        if dims:
            prob = torch.flip(prob, dims=dims)
        preds.append(prob.cpu().numpy()[0, 0])
    stack = np.stack(preds, axis=0)
    return stack.mean(axis=0), stack.var(axis=0)


def variance_to_heatmap(var_map: np.ndarray) -> np.ndarray:
    v = var_map.astype(np.float32)
    if v.max() > 0:
        v = (v - v.min()) / (v.max() - v.min() + 1e-8)
    v8 = (v * 255.0).clip(0, 255).astype(np.uint8)
    return cv2.applyColorMap(v8, cv2.COLORMAP_JET)


# -----------------------------
# Caching (model + example images)
# -----------------------------
@st.cache_resource(show_spinner=False)
def get_device_and_model() -> Tuple[torch.device, torch.nn.Module]:
    """Load model once; prefer CUDA if available."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet(in_ch=1, out_ch=1, base=64).to(device)

    # 🔹 TÄSSÄ LADATAAN PAINOT (tarvittaessa URL:sta)
    weights_path = ensure_model_weights()

    state = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return device, model


@st.cache_data(show_spinner=False)
def load_example(path: str) -> Optional[np.ndarray]:
    if os.path.exists(path):
        return cv2.imread(path, cv2.IMREAD_COLOR)
    return None


# -----------------------------
# Streamlit UI
# -----------------------------
def main() -> None:
    st.set_page_config(page_title=TITLE, page_icon="🩺", layout="wide")
    st.title(TITLE)

    # --- Sidebar ---
    with st.sidebar:
        st.subheader("Input")
        uploaded = st.file_uploader("Upload PNG/JPG (max ~10 MB)", type=["png", "jpg", "jpeg"])
        st.caption("Or use one of the example images below.")

        cols = st.columns(3)
        labels = ["Load example 1", "Load example 2", "Load example 3"]
        for i, path in enumerate(EXAMPLE_IMAGES):
            img = load_example(path)
            if img is not None:
                if cols[i].button(labels[i]):
                    st.session_state["loaded_example"] = path
                    st.session_state.pop("selected_test_name", None)

        st.subheader("Test set browser")
        test_list_path = "data/splits/test.txt"
        test_names: list[str] = []
        if os.path.exists(test_list_path):
            with open(test_list_path, "r") as f:
                test_names = [ln.strip() for ln in f if ln.strip()]

        if "test_idx" not in st.session_state:
            st.session_state["test_idx"] = 0

        if test_names:
            sel = st.selectbox(
                "Select test image",
                options=list(range(len(test_names))),
                format_func=lambda i: test_names[i],
                index=min(st.session_state["test_idx"], len(test_names) - 1),
            )
            st.session_state["test_idx"] = sel
            st.session_state["selected_test_name"] = test_names[sel]

            c1, c2, c3 = st.columns(3)
            if c1.button("Prev"):
                st.session_state["test_idx"] = (st.session_state["test_idx"] - 1) % len(test_names)
                st.session_state["selected_test_name"] = test_names[st.session_state["test_idx"]]
            if c2.button("Next"):
                st.session_state["test_idx"] = (st.session_state["test_idx"] + 1) % len(test_names)
                st.session_state["selected_test_name"] = test_names[st.session_state["test_idx"]]

            auto = c3.checkbox("Auto-cycle", value=False)
            if auto:
                interval = st.slider("Cycle interval (sec)", 2, 10, 4, key="cycle_interval")
                time.sleep(interval)
                st.session_state["test_idx"] = (st.session_state["test_idx"] + 1) % len(test_names)
                st.session_state["selected_test_name"] = test_names[st.session_state["test_idx"]]
                st.experimental_rerun()
        else:
            st.caption("No test list found (data/splits/test.txt).")

        st.subheader("Segmentation Options")
        thr = st.slider("Threshold", 0.10, 0.90, 0.50, 0.01)
        use_tta = st.checkbox("TTA (flip-ensemble)", value=True)
        use_pp = st.checkbox("Post-process (closing + largest component)", value=True)

        st.subheader("About")
        st.caption("This demo runs a U-Net model trained for liver segmentation.")

    # --- Resolve input ---
    image_bgr = None
    meta: Dict[str, Any] = {}

    if uploaded is not None:
        uploaded.seek(0, os.SEEK_END)
        size_mb = uploaded.tell() / (1024 * 1024)
        uploaded.seek(0)
        if size_mb > MAX_UPLOAD_MB:
            st.error(f"File is too large ({size_mb:.1f} MB). Max allowed is {MAX_UPLOAD_MB} MB.")
            return
        file_bytes = np.frombuffer(uploaded.read(), np.uint8)
        image_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        meta["source"] = f"uploaded:{uploaded.name}"
        st.session_state.pop("loaded_example", None)
        st.session_state.pop("selected_test_name", None)

    elif st.session_state.get("selected_test_name"):
        name = st.session_state["selected_test_name"]
        test_path = os.path.join("data", "Images", name)
        img = load_example(test_path)
        if img is not None:
            image_bgr = img.copy()
            meta["source"] = f"test:{name}"

    elif "loaded_example" in st.session_state and st.session_state["loaded_example"]:
        p = st.session_state["loaded_example"]
        img = load_example(p)
        if img is not None:
            image_bgr = img.copy()
            meta["source"] = p

    # --- Tabs ---
    tab_overlay, tab_mask, tab_unc, tab_cmp = st.tabs(["Overlay", "Mask", "Uncertainty", "Compare"])
    run = st.button("Run segmentation", type="primary", use_container_width=True)

    if image_bgr is None:
        st.info("Upload an image or choose an example.")
        return

    st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="Input image", use_container_width=True)

    if run:
        device, model = get_device_and_model()
        resized, ten = preprocess(image_bgr, size=INFER_SIZE)

        if use_tta:
            prob_mean, prob_var = tta_uncertainty(model, ten, device)
            prob = prob_mean
            unc_heat = variance_to_heatmap(prob_var)
        else:
            logits = forward_logits(model, ten, device)
            prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
            unc_heat = None

        bin01 = (prob > thr).astype(np.uint8)
        if use_pp:
            bin01 = postprocess_mask(bin01)

        mask_u8 = (bin01 * 255).astype(np.uint8)
        overlay = overlay_mask(resized, mask_u8, alpha=0.45)

        meta.update({
            "model": os.path.basename(MODEL_PATH),
            "device": str(device),
            "tta": bool(use_tta),
            "postprocess": bool(use_pp),
            "threshold": float(thr),
            "size": list(INFER_SIZE),
        })
        meta_json = json.dumps(meta, indent=2)

        with tab_overlay:
            st.image(overlay, caption="Overlay", channels="BGR", use_container_width=True)
            st.download_button("Download overlay", data=cv2.imencode(".png", overlay)[1].tobytes(),
                               file_name="overlay.png")

        with tab_mask:
            st.image(mask_u8, caption="Mask", channels="GRAY", use_container_width=True)
            st.download_button("Download mask", data=cv2.imencode(".png", mask_u8)[1].tobytes(),
                               file_name="mask.png")

        with tab_unc:
            if unc_heat is None:
                st.info("Enable TTA to show uncertainty.")
            else:
                st.image(unc_heat, caption="Uncertainty heatmap", channels="BGR", use_container_width=True)
                st.download_button("Download uncertainty", data=cv2.imencode(".png", unc_heat)[1].tobytes(),
                                   file_name="uncertainty.png")

        with tab_cmp:
            gt01 = None

            if meta.get("source", "").startswith("test:"):
                name = meta["source"].split("test:")[-1]
                gt_name = resolve_mask_name("data/Labels", name)
                if gt_name:
                    gt_path = os.path.join("data", "Labels", gt_name)
                    gt_gray = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
                    if gt_gray is not None:
                        gt_resized = cv2.resize(gt_gray, INFER_SIZE[::-1], interpolation=cv2.INTER_NEAREST)
                        gt01 = binarize_gray_mask(gt_resized)

            elif meta.get("source", "").startswith("data/Images/"):
                name = os.path.basename(meta["source"])
                gt_name = resolve_mask_name("data/Labels", name)
                if gt_name:
                    gt_path = os.path.join("data", "Labels", gt_name)
                    gt_gray = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
                    if gt_gray is not None:
                        gt_resized = cv2.resize(gt_gray, INFER_SIZE[::-1], interpolation=cv2.INTER_NEAREST)
                        gt01 = binarize_gray_mask(gt_resized)

            if gt01 is None:
                st.info("No ground truth available.")
            else:
                iou, pa = iou_pa(bin01, gt01)
                panel = three_panel(resized, gt01, bin01)
                st.image(
                    panel,
                    caption=f"IoU={iou:.3f}, PA={pa:.3f}",
                    channels="BGR",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
