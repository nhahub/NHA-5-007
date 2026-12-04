"""Training loop, class-balance helpers and evaluation metrics used by 02_CheXpertAI_Training.ipynb.
Every metric honours the loss mask: entries with mask 0 (uncertain) are ignored, never counted as negatives."""
import copy
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from config import ALL_LABELS, HISTORY_PATH, RESUME_PATH
from model import save_checkpoint


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def hardware_summary():
    lines = [f"PyTorch {torch.__version__}"]
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        lines.append(f"GPU: {p.name} | VRAM {p.total_memory / 2**30:.1f} GiB | CUDA {torch.version.cuda}")
    else:
        lines.append("GPU: none -> training would run on the CPU (very slow)")
    try:
        import psutil
        vm = psutil.virtual_memory()
        lines.append(f"RAM: {vm.total / 2**30:.1f} GiB total, {vm.available / 2**30:.1f} GiB free")
    except ImportError:
        pass
    return "\n".join(lines)


def make_loader(dataset, batch_size, shuffle, num_workers, device):
    kw = dict(batch_size=batch_size, shuffle=shuffle, drop_last=shuffle and len(dataset) > batch_size,
              num_workers=num_workers, pin_memory=(device.type == "cuda"))
    if num_workers > 0:
        # persistent workers only for training: each one keeps a copy of the dataset in RAM
        kw.update(persistent_workers=bool(shuffle), prefetch_factor=2)
    return DataLoader(dataset, **kw)


# ------------------------------------------------------------------- loss and balance --
def masked_bce(logits, y, m, pos_weight=None):
    loss = F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pos_weight, reduction="none")
    return (loss * m).sum() / m.sum().clamp(min=1.0)


def positive_rate(y, m):
    return (y * m).sum(0) / np.maximum(m.sum(0), 1)


def compute_pos_weight(y, m, clip=10.0):
    pos, neg = (y * m).sum(0), ((1 - y) * m).sum(0)
    return np.clip(neg / np.maximum(pos, 1), 1.0, clip).astype(np.float32)


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def prior_and_offset(mode, y_nat, m_nat, y_train, m_train, pos_weight=None):
    """(initial head probabilities, logit offset). The offset maps probabilities learned on a re-balanced or
    re-weighted training set back to the natural prevalence; it is stored in the checkpoint."""
    nat, tr = positive_rate(y_nat, m_nat), positive_rate(y_train, m_train)
    if mode == "label_quota":
        return tr, (_logit(nat) - _logit(tr)).astype(np.float32)
    if mode == "pos_weight" and pos_weight is not None:
        w = np.asarray(pos_weight, dtype=np.float64)
        return 1 / (1 + np.exp(-(_logit(nat) + np.log(w)))), (-np.log(w)).astype(np.float32)
    return nat, np.zeros(len(nat), dtype=np.float32)


@torch.inference_mode()
def predict_loader(model, loader, device, amp=False, desc="predict", progress=True):
    """(targets, raw probabilities, mask) as numpy arrays. A batch that overflows in half precision is redone in full precision."""
    model.eval()
    ys, ps, ms = [], [], []
    for x, y, m in (tqdm(loader, desc=desc, leave=False) if progress else loader):
        x = x.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(x)
        if not torch.isfinite(logits).all():
            logits = model(x)
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(y.numpy())
        ms.append(m.numpy())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ms)


def benchmark_training(model, loader, device, cfg, steps=20, warmup=3, pos_weight=None):
    """Measure real training speed on a copy of the model: images/s, time the GPU waits for data, peak GPU memory."""
    net = copy.deepcopy(model).to(device).train()
    opt = torch.optim.SGD(net.parameters(), lr=0.0)
    use_amp = bool(cfg.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pw = torch.tensor(pos_weight, device=device) if pos_weight is not None else None
    wait = step = 0.0
    n_img, t = 0, time.time()
    for i, (x, y, m) in enumerate(loader):
        got = time.time()
        if i >= warmup:
            wait += got - t
        x, y, m = x.to(device), y.to(device), m.to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            out = net(x)
        loss = masked_bce(out, y, m, pw)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.time()
        if i >= warmup:
            step += t - got
            n_img += len(x)
        if i + 1 >= steps + warmup:
            break
    peak = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else float("nan")
    del net, opt
    total = max(wait + step, 1e-9)
    return {"images_per_sec": n_img / total, "data_wait_pct": 100 * wait / total, "peak_gpu_gib": peak}


# ------------------------------------------------------------------------ training --
class EarlyStopping:
    """Stop when the score has not improved by `min_delta` for `patience` epochs. NaN never counts as improvement."""

    def __init__(self, patience=3, min_delta=1e-3):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.counter, self.should_stop = -np.inf, 0, False

    def step(self, score):
        improved = bool(np.isfinite(score) and score > self.best + self.min_delta)
        if improved:
            self.best, self.counter = float(score), 0
        else:
            self.counter += 1
            self.should_stop = self.counter >= self.patience
        return improved


@torch.inference_mode()
def preflight(model, loader, device, use_amp):
    """Run one batch before training: (inputs finite, weights finite, full-precision output finite, half-precision output finite)."""
    was_training = model.training
    model.eval()
    x = next(iter(loader))[0].to(device)
    weights_ok = all(bool(torch.isfinite(v).all()) for v in model.state_dict().values() if v.is_floating_point())
    full_ok = bool(torch.isfinite(model(x).float()).all())
    half_ok = True
    if use_amp:
        with torch.autocast(device.type, dtype=torch.float16):
            half_ok = bool(torch.isfinite(model(x).float()).all())
    model.train(was_training)
    return bool(torch.isfinite(x).all()), weights_ok, full_ok, half_ok


def fit(model, train_loader, val_loader, cfg, device, ckpt_path, labels, pos_weight=None, extra_meta=None):
    """AdamW + ReduceLROnPlateau, validation every epoch on the held-out split, best epoch saved, Early Stopping.
    After every epoch the full state is saved, so an interrupted run resumes when cfg.resume is True."""
    use_amp = bool(cfg.amp and device.type == "cuda")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.3, patience=1)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pw = torch.tensor(pos_weight, device=device) if pos_weight is not None else None
    stopper = EarlyStopping(cfg.patience, cfg.min_delta)
    history, start_epoch, saved = [], 1, False

    if cfg.resume and RESUME_PATH.exists():
        try:
            st = torch.load(RESUME_PATH, map_location="cpu", weights_only=True)
            if st["labels"] != list(labels):
                raise ValueError("labels differ from the interrupted run")
            model.load_state_dict(st["model"])
            optimizer.load_state_dict(st["optimizer"])
            scheduler.load_state_dict(st["scheduler"])
            scaler.load_state_dict(st["scaler"])
            stopper.best, stopper.counter = st["stopper"]["best"], st["stopper"]["counter"]
            history, start_epoch, saved = st["history"], st["epoch"] + 1, True
            print(f"Resuming after epoch {st['epoch']} (best validation AUROC so far {stopper.best:.4f}).")
        except Exception as exc:
            print(f"Found {RESUME_PATH.name} but could not resume ({exc}); starting from epoch 1.")
            history, start_epoch = [], 1

    inputs_ok, weights_ok, full_ok, half_ok = preflight(model, train_loader, device, use_amp)
    if not weights_ok:
        raise RuntimeError("The network weights contain NaN. Delete checkpoints/last_state.pth, restart the kernel and run again.")
    if not inputs_ok:
        print("WARNING: the first batch of images contains NaN values; check the image files.")
    if not full_ok:
        raise RuntimeError("The network gives non-finite output even in full precision on a finite batch. Restart the kernel; "
                           "if it repeats, reinstall torchvision or run with cfg.pretrained = False to test.")
    if use_amp and not half_ok:
        print("Half precision gives non-finite values on this GPU: training in full precision instead (slower, but it works).")
        use_amp = False
        scaler = torch.amp.GradScaler("cuda", enabled=False)

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        running, seen, skipped = 0.0, 0, 0
        bar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.epochs}", leave=False)
        for x, y, m in bar:
            x, y, m = x.to(device, non_blocking=True), y.to(device, non_blocking=True), m.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = masked_bce(logits, y, m, pw)
            if not torch.isfinite(loss):
                skipped += 1
                bar.set_postfix(loss=f"{running / max(seen, 1):.4f}", skipped=skipped)
                if seen == 0 and skipped >= 30:
                    raise RuntimeError("The first 30 batches all produced a non-finite loss, so nothing is being learned. "
                                       "Set cfg.amp = False in the settings cell and run the diagnostic cell.")
                continue
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * len(x)
            seen += len(x)
            bar.set_postfix(loss=f"{running / max(seen, 1):.4f}", skipped=skipped)
        if skipped:
            print(f"epoch {epoch}: {skipped} batches skipped (non-finite loss)")
        train_time = time.time() - t0
        train_loss = running / max(seen, 1)

        y_v, p_v, m_v = predict_loader(model, val_loader, device, amp=use_amp, desc="validate")
        pc = np.clip(p_v, 1e-7, 1 - 1e-7)
        val_loss = float((-(y_v * np.log(pc) + (1 - y_v) * np.log(1 - pc)) * m_v).sum() / max(m_v.sum(), 1.0))
        val_auc = mean_auroc(y_v, p_v, m_v)
        scheduler.step(val_auc if np.isfinite(val_auc) else 0.0)

        improved = stopper.step(val_auc)
        if improved:
            save_checkpoint(ckpt_path, model, labels, epoch=epoch, val_auroc=val_auc, config=cfg.as_dict(), **(extra_meta or {}))
            saved = True
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_auroc": val_auc,
                        "lr": optimizer.param_groups[0]["lr"], "minutes": (time.time() - t0) / 60,
                        "images_per_sec": seen / max(train_time, 1e-9), "best": improved})
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(), "stopper": {"best": stopper.best, "counter": stopper.counter},
                    "history": history, "epoch": epoch, "labels": list(labels)}, RESUME_PATH)
        print(f"epoch {epoch:>2}/{cfg.epochs}  train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  val_AUROC {val_auc:.4f}  "
              f"lr {optimizer.param_groups[0]['lr']:.1e}  {(time.time() - t0) / 60:.1f} min ({seen / max(train_time, 1e-9):.0f} img/s)  "
              f"{'<- saved best' if improved else f'(no improvement {stopper.counter}/{cfg.patience})'}", flush=True)
        if stopper.should_stop:
            print(f"Early stopping: no improvement for {cfg.patience} epochs. Best validation AUROC {stopper.best:.4f}.")
            break

    if not saved:
        print("WARNING: validation AUROC was never finite; saving the last weights instead of a best epoch.")
        save_checkpoint(ckpt_path, model, labels, epoch=len(history), val_auroc=float("nan"), config=cfg.as_dict(), **(extra_meta or {}))

    RESUME_PATH.unlink(missing_ok=True)
    hist = pd.DataFrame(history)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    hist.to_csv(HISTORY_PATH, index=False)
    return hist


# ------------------------------------------------------------------------- metrics --
def _valid(y, p, m, i):
    keep = (m[:, i] > 0) & np.isfinite(p[:, i])
    return y[keep, i].astype(int), p[keep, i]


def mean_auroc(y, p, m):
    """Mean AUROC over labels that have both classes among the usable entries."""
    scores = []
    for i in range(y.shape[1]):
        yt, pt = _valid(y, p, m, i)
        if len(yt) and yt.min() != yt.max():
            scores.append(roc_auc_score(yt, pt))
    return float(np.mean(scores)) if scores else float("nan")


def best_f1_thresholds(y, p, m):
    """Per-label cut-off with the best F1. Choose it on the tuning split, never on the test set."""
    thr = []
    for i in range(y.shape[1]):
        yt, pt = _valid(y, p, m, i)
        if yt.sum() == 0 or yt.sum() == len(yt):
            thr.append(0.5)
            continue
        prec, rec, t = precision_recall_curve(yt, pt)
        f1 = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
        thr.append(float(t[int(np.argmax(f1))]))
    return np.array(thr)


def recall_thresholds(y, p, m, target=0.8):
    """Per-label highest cut-off that still finds at least `target` of the positives (a sensitive level)."""
    thr = []
    for i in range(y.shape[1]):
        yt, pt = _valid(y, p, m, i)
        if yt.sum() == 0 or yt.sum() == len(yt):
            thr.append(0.5)
            continue
        _, rec, t = precision_recall_curve(yt, pt)
        ok = np.where(rec[:-1] >= target)[0]
        thr.append(float(t[ok[-1]] if len(ok) else t[0]))
    return np.array(thr)


def per_label_metrics(y, p, m, thresholds=0.5, labels=ALL_LABELS):
    """One row per label: AUROC, AUPRC, precision, recall, F1, accuracy, specificity and the confusion matrix."""
    thresholds = np.broadcast_to(np.asarray(thresholds, dtype=float), (len(labels),))
    rows = []
    for i, label in enumerate(labels):
        yt, pt = _valid(y, p, m, i)
        pred = (pt >= thresholds[i]).astype(int)
        n_pos, n_neg = int(yt.sum()), int((1 - yt).sum())
        row = {"Label": label, "Threshold": round(float(thresholds[i]), 3), "n_used": len(yt), "n_pos": n_pos, "n_neg": n_neg}
        if len(yt) == 0:
            rows.append(row)
            continue
        tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
        row.update({
            "AUROC": roc_auc_score(yt, pt) if n_pos > 0 and n_neg > 0 else np.nan,
            "AUPRC": average_precision_score(yt, pt) if n_pos > 0 else np.nan,
            "Precision": precision_score(yt, pred, zero_division=0), "Recall": recall_score(yt, pred, zero_division=0),
            "F1": f1_score(yt, pred, zero_division=0), "Accuracy": accuracy_score(yt, pred),
            "Specificity": tn / (tn + fp) if (tn + fp) else np.nan,
            "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
        })
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_auroc_ci(y, p, m, labels=ALL_LABELS, n_boot=300, seed=0):
    """95% bootstrap interval of the AUROC per label (NaN when a label has fewer than 2 positives or negatives)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(len(labels)):
        yt, pt = _valid(y, p, m, i)
        if yt.sum() < 2 or (1 - yt).sum() < 2:
            out.append((np.nan, np.nan))
            continue
        vals = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(yt), len(yt))
            if yt[idx].min() != yt[idx].max():
                vals.append(roc_auc_score(yt[idx], pt[idx]))
        out.append((np.percentile(vals, 2.5), np.percentile(vals, 97.5)) if vals else (np.nan, np.nan))
    return pd.DataFrame(out, columns=["AUROC_low", "AUROC_high"], index=list(labels))
