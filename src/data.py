"""CSV reading, label policies, patient-level splits, preprocessing and the Dataset."""
import hashlib
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import ALL_LABELS, DATA_ROOT, IMAGE_SIZE, MEAN, STD

_PREFIX = re.compile(r"^CheXpert-v1\.0(-small)?/")
_PATIENT = re.compile(r"(patient\d+)")
_STUDY = re.compile(r"(patient\d+/study\d+)")


def resolve_path(csv_path, root=None):
    rel = _PREFIX.sub("", str(csv_path).replace("\\", "/"))
    return Path(root or DATA_ROOT) / rel


def read_split(csv_path):
    """Read a CheXpert csv unchanged and add `patient` and `study` columns."""
    df = pd.read_csv(csv_path)
    missing = [c for c in ALL_LABELS + ["Path"] if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {missing}")
    df["patient"] = df["Path"].str.extract(_PATIENT)[0]
    df["study"] = df["Path"].str.extract(_STUDY)[0]
    return df


def build_targets(df, labels=ALL_LABELS, uncertain_policy="mask", missing_policy="zeros"):
    """(targets, mask) as float32 arrays (N, len(labels)). mask 0 = entry ignored in the loss and the metrics.
    Values: 1 positive, 0 negative, -1 uncertain, blank = not mentioned. No row is ever deleted."""
    if uncertain_policy not in ("mask", "ones", "zeros"):
        raise ValueError(f"uncertain_policy={uncertain_policy!r}")
    if missing_policy not in ("zeros", "mask"):
        raise ValueError(f"missing_policy={missing_policy!r}")
    raw = df[list(labels)].to_numpy(dtype=np.float32)
    nan, unc = np.isnan(raw), raw == -1
    y = np.where(nan | unc, 0.0, raw).astype(np.float32)
    m = np.ones_like(y)
    if uncertain_policy == "mask":
        m[unc] = 0
    elif uncertain_policy == "ones":
        y[unc] = 1
    if missing_policy == "mask":
        m[nan] = 0
    return y, m


def patient_split(df, frac=0.05, seed=42):
    """Split by patient so nobody appears in both parts. Returns (rest, held_out)."""
    patients = np.array(sorted(df["patient"].dropna().unique()))
    np.random.default_rng(seed).shuffle(patients)
    held = set(patients[: max(1, int(len(patients) * frac))])
    is_held = df["patient"].isin(held)
    return df[~is_held].reset_index(drop=True), df[is_held].reset_index(drop=True)


def subsample(df, n, seed=42):
    if n is None or len(df) <= n:
        return df.reset_index(drop=True)
    return df.sample(n, random_state=seed).reset_index(drop=True)


def quota_sample(df, labels, per_label, healthy=0, uncertain_policy="mask", missing_policy="zeros", seed=42):
    """Training subset with about `per_label` positive images for every label (all it has if fewer), plus `healthy`
    clean negatives. Rare labels are served first. Returns (subset, report). Use for training data only."""
    labels = list(labels)
    y, m = build_targets(df, labels, uncertain_policy, missing_policy)
    pos = (y * m) > 0
    rng = np.random.default_rng(seed)
    sel = np.zeros(len(df), dtype=bool)
    for j in np.argsort(pos.sum(0)):
        counts = pos[sel].sum(0)
        need = per_label - counts[j]
        cand = np.where(pos[:, j] & ~sel)[0]
        if need <= 0 or len(cand) == 0:
            continue
        penalty = pos[cand][:, counts >= per_label].sum(1) + rng.random(len(cand)) * 0.5
        sel[cand[np.argsort(penalty)[:need]]] = True
    n_pos_images = int(sel.sum())
    n_healthy = 0
    if healthy:
        clean = ~pos.any(1) & ~(df[labels] == -1).any(axis=1).to_numpy() & ~sel
        pref = clean & (df["No Finding"].to_numpy() == 1) if "No Finding" in df else clean
        for pool in (pref, clean & ~pref):
            need = healthy - n_healthy
            idx = np.where(pool)[0]
            if need > 0 and len(idx):
                take = rng.choice(idx, min(need, len(idx)), replace=False)
                sel[take] = True
                n_healthy += len(take)
    out = df[sel].sample(frac=1, random_state=seed).reset_index(drop=True)
    report = pd.DataFrame({
        "positives available": pos.sum(0), "quota": per_label, "positives selected": pos[sel].sum(0),
        "natural % positive": (100 * pos.mean(0)).round(2), "selected % positive": (100 * pos[sel].mean(0)).round(2),
    }, index=labels)
    report.attrs.update(images_for_positives=n_pos_images, healthy_images=n_healthy, total=int(sel.sum()))
    return out, report


def find_duplicate_images(df, reference_dfs, root=None):
    """Boolean Series: rows of `df` whose image file is byte-identical to one in `reference_dfs`.
    Only files of equal size are hashed."""
    def md5(p):
        return hashlib.md5(resolve_path(p, root).read_bytes()).hexdigest()

    by_size = {}
    for idx, p in df["Path"].items():
        try:
            by_size.setdefault(resolve_path(p, root).stat().st_size, []).append((idx, p))
        except OSError:
            pass
    dup, own_hash = pd.Series(False, index=df.index), {}
    for ref in reference_dfs:
        for p in ref["Path"]:
            try:
                size = resolve_path(p, root).stat().st_size
            except OSError:
                continue
            if size in by_size:
                h = md5(p)
                for idx, q in by_size[size]:
                    if idx not in own_hash:
                        own_hash[idx] = md5(q)
                    if own_hash[idx] == h:
                        dup[idx] = True
    return dup


def get_transform(image_size=IMAGE_SIZE, train=False, mean=MEAN, std=STD):
    """The single preprocessing definition (the GUI uses it with train=False). No horizontal flip: it would put the heart on the right."""
    ops = [transforms.Resize((image_size, image_size))]
    if train:
        ops += [transforms.RandomAffine(degrees=7, translate=(0.04, 0.04), scale=(0.95, 1.05)),
                transforms.ColorJitter(brightness=0.15, contrast=0.15)]
    ops += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(ops)


class XrayDataset(Dataset):
    """Yields (image tensor, targets, mask). An unreadable file becomes a black image with an all-zero mask."""

    def __init__(self, df, transform, labels=ALL_LABELS, uncertain_policy="mask", missing_policy="zeros", root=None):
        self.paths = df["Path"].tolist()
        self.targets, self.mask = build_targets(df, labels, uncertain_policy, missing_policy)
        self.transform = transform
        self.root = root

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        path = resolve_path(self.paths[i], self.root)
        try:
            image = Image.open(path).convert("RGB")
            mask = torch.from_numpy(self.mask[i])
        except Exception as exc:
            warnings.warn(f"Unreadable image {path}: {exc}")
            image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE))
            mask = torch.zeros(self.targets.shape[1])
        return self.transform(image), torch.from_numpy(self.targets[i]), mask
