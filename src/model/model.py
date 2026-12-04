"""Model, checkpoint I/O, inference, Grad-CAM and the input check. Notebooks and GUI use exactly this code."""
import os
import tempfile
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import colormaps
from PIL import Image
from torchvision import models

from config import (ALL_LABELS, ARCH, CHECKPOINT_PATH, DEFAULT_LABELS, IMAGE_SIZE, MAX_SATURATION, MAX_WHITE, MEAN,
                    STD)
from data import get_transform

CHECKPOINT_VERSION = 3


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(num_labels=len(DEFAULT_LABELS), pretrained=False, prior=None):
    """DenseNet121 with one output per label. `prior` sets the head bias so training starts at sensible probabilities."""
    weights = models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.densenet121(weights=weights)
    model.classifier = nn.Linear(model.classifier.in_features, num_labels)
    if prior is not None:
        p = np.clip(np.asarray(prior, dtype=np.float32), 1e-4, 1 - 1e-4)
        with torch.no_grad():
            model.classifier.bias.copy_(torch.from_numpy(np.log(p / (1 - p))))
    return model


# ------------------------------------------------------------------ checkpoints --
def _atomic_save(obj, path):
    path = os.fspath(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", suffix=".tmp")
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def save_checkpoint(path, model, labels, **meta):
    payload = {
        "version": CHECKPOINT_VERSION, "arch": ARCH, "labels": list(labels), "image_size": IMAGE_SIZE,
        "mean": list(MEAN), "std": list(STD), "saved_at": datetime.now().isoformat(timespec="seconds"),
        "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **meta,
    }
    _atomic_save(payload, path)


def read_checkpoint(path, device="cpu"):
    ckpt = torch.load(os.fspath(path), map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or "model_state" not in ckpt or "labels" not in ckpt:
        raise ValueError("Old-format checkpoint. Retrain with 02_CheXpertAI_Training.ipynb.")
    if ckpt.get("arch") != ARCH:
        raise ValueError(f"Checkpoint architecture {ckpt.get('arch')!r} != {ARCH!r}.")
    unknown = [l for l in ckpt["labels"] if l not in ALL_LABELS]
    if unknown:
        raise ValueError(f"Unknown labels in checkpoint: {unknown}")
    head = ckpt["model_state"]["classifier.weight"].shape[0]
    if head != len(ckpt["labels"]):
        raise ValueError(f"Checkpoint head has {head} outputs but lists {len(ckpt['labels'])} labels.")
    return ckpt


def update_checkpoint(path, **meta):
    """Add or overwrite metadata (decision levels, input guard) without touching the weights."""
    ckpt = read_checkpoint(path)
    ckpt.update(meta)
    _atomic_save(ckpt, path)


def load_checkpoint(path=CHECKPOINT_PATH, device=None):
    """(model in eval mode, metadata). meta['labels'] is the output order."""
    device = device or get_device()
    ckpt = read_checkpoint(path, device="cpu")
    model = build_model(num_labels=len(ckpt["labels"]), pretrained=False)
    model.load_state_dict(ckpt["model_state"])
    meta = {k: v for k, v in ckpt.items() if k != "model_state"}
    return model.to(device).eval(), meta


# -------------------------------------------------------------------- inference --
def shift_probs(probs, logit_offset=None):
    """Map probabilities of a re-balanced training set back to natural prevalence (ranking is unchanged)."""
    probs = np.asarray(probs, dtype=np.float64)
    if logit_offset is None or not np.any(logit_offset):
        return probs.astype(np.float32)
    p = np.clip(probs, 1e-7, 1 - 1e-7)
    return (1 / (1 + np.exp(-(np.log(p / (1 - p)) + np.asarray(logit_offset))))).astype(np.float32)


def _tensor(image, meta, device):
    tf = get_transform(meta.get("image_size", IMAGE_SIZE), train=False, mean=meta.get("mean", MEAN), std=meta.get("std", STD))
    return tf(image.convert("RGB")).unsqueeze(0).to(device)


@torch.inference_mode()
def predict(model, image, meta, device=None):
    """Probabilities for meta['labels'] of one PIL image."""
    device = device or next(model.parameters()).device
    model.eval()
    p = torch.sigmoid(model(_tensor(image, meta, device)))[0].float().cpu().numpy()
    return shift_probs(p, meta.get("logit_offset"))


def finding_levels(probs, meta):
    """Per finding: 2 = likely, 1 = possible (weaker signal, tuned not to miss findings), 0 = not detected."""
    probs = np.asarray(probs)
    likely = np.asarray(meta.get("thresholds") or [0.5] * len(probs), dtype=np.float64)
    possible = np.minimum(np.asarray(meta.get("screen_thresholds") or likely, dtype=np.float64), likely)
    return (probs >= possible).astype(int) + (probs >= likely).astype(int)


def gradcam_map(model, image, meta, index, device=None):
    """Grad-CAM for output `index`: array (size, size) in [0, 1]."""
    device = device or next(model.parameters()).device
    model.eval()
    with torch.enable_grad():
        x = _tensor(image, meta, device)
        feats = F.relu(model.features(x))
        feats.retain_grad()
        logits = model.classifier(F.adaptive_avg_pool2d(feats, 1).flatten(1))
        model.zero_grad(set_to_none=True)
        logits[0, index].backward()
        weights = feats.grad.mean((2, 3), keepdim=True)
        cam = F.relu((weights * feats).sum(1, keepdim=True))
        cam = F.interpolate(cam, x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


def overlay_cam(image, cam, alpha=0.45):
    image = image.convert("RGB")
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize(image.size, Image.BILINEAR)
    heat = colormaps["jet"](np.asarray(cam_img, dtype=np.float32) / 255)[..., :3]
    base = np.asarray(image, dtype=np.float32) / 255
    return Image.fromarray((np.clip((1 - alpha) * base + alpha * heat, 0, 1) * 255).astype(np.uint8))


# ------------------------------------------------------- input check (is it a chest X-ray?) --
def image_stats(image):
    """(mean colour saturation, share of near-white pixels) of a picture."""
    a = np.asarray(image.convert("RGB").resize((128, 128)), dtype=np.float32) / 255
    return float((a.max(2) - a.min(2)).mean()), float((a.min(2) > 0.92).mean())


def passes_quick_check(image):
    """X-rays are grayscale and mostly dark or mid-grey: colour photos, pages and screenshots fail."""
    saturation, white = image_stats(image)
    return saturation <= MAX_SATURATION and white <= MAX_WHITE


def _pooled_features(model, x):
    return F.adaptive_avg_pool2d(F.relu(model.features(x)), 1).flatten(1)


@torch.inference_mode()
def extract_features(model, x):
    """Features (n, 1024) of a normalised batch tensor that is already on the model's device."""
    model.eval()
    return _pooled_features(model, x).float().cpu().numpy()


def guard_scores(feats, guard):
    """(distance in the main feature directions, residual) per row; higher = less like a real chest X-ray."""
    mean = np.asarray(guard["mean"], dtype=np.float64)
    comps = np.asarray(guard["components"], dtype=np.float64)
    var = np.asarray(guard["var"], dtype=np.float64)
    xc = np.asarray(feats, dtype=np.float64) - mean
    proj = xc @ comps.T
    return (proj ** 2 / var).sum(1) / len(var), ((xc - proj @ comps) ** 2).sum(1)


def fit_input_guard(feats, k=64, quantile=99.5, margin=1.5, seed=0):
    """Learn what real X-rays look like to the network. One half of `feats` builds the reference, the other half
    sets the limits (`quantile` percentile x `margin`). Stored as tensors so the checkpoint loads with weights_only."""
    feats = np.asarray(feats, dtype=np.float64)
    order = np.random.default_rng(seed).permutation(len(feats))
    half = len(feats) // 2
    fit_f, cal_f = feats[order[:half]], feats[order[half:]]
    mean = fit_f.mean(0)
    _, s, vt = np.linalg.svd(fit_f - mean, full_matrices=False)
    k = max(1, min(k, vt.shape[0], half - 1))
    guard = {"mean": torch.tensor(mean, dtype=torch.float32), "components": torch.tensor(vt[:k], dtype=torch.float32),
             "var": torch.tensor(s[:k] ** 2 / max(half - 1, 1), dtype=torch.float32)}
    m, r = guard_scores(cal_f, guard)
    guard["m_thr"] = float(np.percentile(m, quantile) * margin)
    guard["r_thr"] = float(np.percentile(r, quantile) * margin)
    return guard


def is_xray_like(scores, guard):
    m, r = scores
    return (np.asarray(m) <= guard["m_thr"]) & (np.asarray(r) <= guard["r_thr"])


def check_input(model, image, meta, device=None):
    """{'ok': bool, 'reason': None | 'picture' | 'features'}. The quick check always runs; the feature check runs when
    the checkpoint contains an input guard."""
    if not passes_quick_check(image):
        return {"ok": False, "reason": "picture"}
    guard = meta.get("input_guard")
    if not guard:
        return {"ok": True, "reason": None}
    device = device or next(model.parameters()).device
    ok = bool(is_xray_like(guard_scores(extract_features(model, _tensor(image, meta, device)), guard), guard)[0])
    return {"ok": ok, "reason": None if ok else "features"}

