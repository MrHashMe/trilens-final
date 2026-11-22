"""Training loops for all TriLens neural models (Tier1, SSL, Conn, Image, Text, Fusion, MiniLM).

Hard Invariants:
- I2: Every supervised trainer calls ``Ledger.require(...)`` before step 0; SSL strips labels (``assert y is None``).
- I5: Stage-1 encoders train independently; Stage-2 fusion asserts all Stage-1 encoders are frozen.
- Multi-seed resumability (``--seed <S>``), 20-ep cosine schedule + SWA (final 30%), Logit-Adjusted CE + SupCon,
  composite selection ``S_sel = 0.45*F1 + 0.35*AUROC_OOD + 0.20*(1 - ECE_adj)``, CSV + TensorBoard + pure-Python
  ``experiments/wandb_export/runs.jsonl`` offline logging.
"""

import csv
import json
import math
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F
from loguru import logger
from safetensors.torch import load_file
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.tensorboard import SummaryWriter

from trilens.data.dataset import UNKNOWN, WindowSet, augment, classes, collate, load_windows
from trilens.data.fetch import sha256_file
from trilens.data.ledger import Ledger
from trilens.data.traffic_image import load_traffic_images
from trilens.data.windows import CONTEXT, REL_T_IDX, event_feature_names
from trilens.evaluation.calibration import ece_table, softmax
from trilens.models.conn import ConnTransformer
from trilens.models.fusion import DecoupledFusionModule, assert_encoders_frozen
from trilens.models.image import TrafficImageCNN
from trilens.models.ood import DeepKNN
from trilens.models.ssl import (
    SWAWeightAverager,
    logit_adjusted_ce,
    pretrain_conn_mem,
    pretrain_image_masked_patch,
    supcon_loss,
)
from trilens.models.tier1 import Tier1MLP, extract_tier1_features
from trilens.utils.config import Config, config_hash
from trilens.utils.provenance import ReleaseEntry, ReleaseFile, ReleaseManifest, git_sha, write_json
from trilens.utils.seed import make_repeatable


class RunLog:
    """Offline tracker writing per-epoch CSV + TensorBoard + pure-Python W&B-compatible JSONL."""

    def __init__(self, cfg: Config, name: str, metadata: dict[str, object] | None = None) -> None:
        """Start a fresh CSV and TensorBoard run directory for ``name``."""
        self.cfg = cfg
        self.name = name
        self.metadata = metadata or {}
        self.csv = cfg.paths.outputs / "training" / f"{name}_epochs.csv"
        self.csv.parent.mkdir(parents=True, exist_ok=True)
        self.csv.unlink(missing_ok=True)
        tb_dir = cfg.paths.experiments / "tensorboard" / name
        shutil.rmtree(tb_dir, ignore_errors=True)
        tb_dir.mkdir(parents=True, exist_ok=True)
        self.tb = SummaryWriter(str(tb_dir))
        self._history: list[dict[str, float]] = []

    def row(self, step: int, values: dict[str, float]) -> None:
        """Append one evaluation row to CSV, TensorBoard, and loguru."""
        new = not self.csv.exists()
        rounded = {k: round(v, 6) if isinstance(v, float) else v for k, v in values.items()}
        with self.csv.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rounded))
            if new:
                w.writeheader()
            w.writerow(rounded)
        self._history.append(rounded)
        for k, v in values.items():
            if k not in ("epoch", "step") and isinstance(v, (int, float)) and math.isfinite(float(v)):
                self.tb.add_scalar(f"{self.name}/{k}", float(v), step)
        self.tb.flush()
        logger.bind(run=self.name, **rounded).info("evaluation")

    def finish(self, summary: dict[str, object]) -> None:
        """Close TensorBoard writer and append run summary to ``experiments/wandb_export/runs.jsonl``."""
        self.tb.close()
        out = self.cfg.paths.experiments / "wandb_export" / "runs.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        rec = {
            "run_name": self.name,
            "utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_sha": git_sha(),
            "config_hash": config_hash(self.cfg),
            "config": self.metadata,
            "summary": summary,
            "epochs_logged": len(self._history),
        }
        with out.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")


def _release(cfg: Config, key: str, src: Path, files: list[Path], metric: dict[str, float]) -> None:
    """Copy the selected checkpoint into checkpoints/release/ and record a pointer with hashes."""
    rel = cfg.paths.checkpoints / "release"
    rel.mkdir(parents=True, exist_ok=True)
    manifest_path = rel / "manifest.json"
    manifest = ReleaseManifest.model_validate_json(manifest_path.read_text(encoding="utf-8")) \
        if manifest_path.exists() else ReleaseManifest()
    copied = []
    sub = rel / key
    shutil.rmtree(sub, ignore_errors=True)
    sub.mkdir(parents=True)
    for f in files:
        dest = sub / f.name
        shutil.copy2(f, dest)
        copied.append(ReleaseFile(file=dest.relative_to(rel).as_posix(), sha256=sha256_file(dest)))
    entry = ReleaseEntry(
        selected_from=src.as_posix(), files=copied, validation=metric, git_sha=git_sha(),
        config_hash=config_hash(cfg),
    )
    write_json(
        manifest_path,
        ReleaseManifest.model_validate({**manifest.model_dump(), key: entry.model_dump()})
        .model_dump(mode="json", exclude_none=True),
    )
    logger.bind(key=key, selected_from=src.as_posix(), files=[c.file for c in copied], validation=metric).info(
        "checkpoint released"
    )


def _batches(lengths: np.ndarray, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Shuffled batches of similar length (sort inside chunks of 20 batches) to limit padding."""
    perm = rng.permutation(len(lengths))
    chunk = batch_size * 20
    out = []
    for i in range(0, len(perm), chunk):
        part = perm[i: i + chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        out += [part[j: j + batch_size] for j in range(0, len(part), batch_size)]
    return [out[i] for i in rng.permutation(len(out))]


def _augment_window(
    ev: np.ndarray,
    ctx: np.ndarray,
    rng: np.random.Generator,
    crop_min: float,
    dropout: float,
    window_seconds: int = 300,
) -> tuple[np.ndarray, np.ndarray]:
    """Augment event matrix AND recompute ``log_events`` (idx 0) and ``log_span_s`` (idx 4) on-the-fly."""
    e_aug = augment(ev, rng, crop_min, dropout)
    c_aug = ctx.copy()
    c_aug[0] = float(np.log1p(len(e_aug)))
    if REL_T_IDX < e_aug.shape[1] and len(e_aug) > 0:
        span_s = max(0.0, float(e_aug[:, REL_T_IDX].max() - e_aug[:, REL_T_IDX].min()) * float(window_seconds))
        c_aug[4] = float(np.log1p(span_s))
    return e_aug, c_aug


def _composite_selection_score(
    logits: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    log_prior: np.ndarray,
    tau_la: float,
    class_weights: np.ndarray | None,
    ece_bins: int = 15,
) -> tuple[float, float, float, float]:
    """Compute ``(S_sel, val_macro_f1, val_ood_auroc, val_ece_adj)`` using exact prior-shift recovery (Spec §5.1)."""
    known = y != UNKNOWN
    z_adj = logits.astype(np.float64).copy()
    if tau_la > 0.0:
        z_adj = z_adj + float(tau_la) * log_prior[None, :]
    elif class_weights is not None:
        z_adj = z_adj - np.log(np.maximum(class_weights, 1e-12))[None, :]
    probs = softmax(z_adj, 1.0)
    pred = probs.argmax(1)
    f1 = float(f1_score(y[known], pred[known], average="macro", labels=list(range(n_classes)), zero_division=0)) \
        if known.any() else 0.0
    msp = probs.max(1)
    ood = float(roc_auc_score((~known).astype(int), -msp)) if (~known).any() and known.any() else 0.5
    if known.any():
        ece, _ = ece_table(msp[known], pred[known] == y[known], ece_bins, "width")
    else:
        ece = 0.0
    s_sel = 0.45 * f1 + 0.35 * ood + 0.20 * (1.0 - float(ece))
    return float(s_sel), f1, ood, float(ece)


def _require_string_ledger(cfg: Config, tr_strings: pl.DataFrame) -> None:
    """Enforce 10k ledger registration on ``strings`` (and ``hard_neg_strings`` when present)."""
    ledger = Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
    if "source" in tr_strings.columns and (tr_strings["source"] == "hard_neg").any():
        base_ids = tr_strings.filter(pl.col("source") != "hard_neg")["id"].to_list()
        hneg_ids = tr_strings.filter(pl.col("source") == "hard_neg")["id"].to_list()
        if base_ids:
            ledger.require("strings", base_ids)
        if hneg_ids:
            ledger.require("hard_neg_strings", hneg_ids)
    else:
        ledger.require("strings", tr_strings["id"].to_list())


def _load_images_for_ws(cfg: Config, ws: WindowSet) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load precomputed ``(rasters, series, periodicity_peak)`` aligned to ``ws.meta['window_id']``."""
    if getattr(ws, "rasters", None) is not None and getattr(ws, "series", None) is not None:
        peaks = (
            ws.periodicity_peak
            if getattr(ws, "periodicity_peak", None) is not None
            else ws.meta["periodicity_peak"].to_numpy().astype(np.float32)
            if "periodicity_peak" in ws.meta.columns
            else np.zeros(len(ws), dtype=np.float32)
        )
        return ws.rasters, ws.series, peaks
    npz_path = cfg.paths.processed / "traffic_images.npz"
    batch = load_traffic_images(npz_path, ws.meta["window_id"].to_list())
    return batch.rasters, batch.series, batch.periodicity_peak


# ---------------------------------------------------------------- inference helpers


@torch.inference_mode()
def predict_conn(
    model: ConnTransformer,
    ws: WindowSet,
    batch_size: int = 64,
    embed: bool = False,
    return_both: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Logits, embeddings, or ``(logits, z_conn)`` for every window in ``ws`` order."""
    model.eval()
    lengths = np.array([len(e) for e in ws.events])
    order = np.argsort(lengths, kind="stable")
    out_lg: list[np.ndarray] = [np.empty(0)] * len(ws)
    out_z: list[np.ndarray] = [np.empty(0)] * len(ws)
    max_events = int(model.arch["max_events"])
    for i in range(0, len(order), batch_size):
        idx = order[i: i + batch_size]
        x, pad, ctx = collate([ws.events[j] for j in idx], ws.context[idx], max_events)
        if return_both:
            lg, z, _ = model.forward_with_embed(x, pad, ctx)
            for j, a, b in zip(idx, lg.cpu().numpy(), z.cpu().numpy(), strict=True):
                out_lg[j], out_z[j] = a, b
        elif embed:
            res = model.embed(x, pad, ctx).cpu().numpy()
            for j, r in zip(idx, res, strict=True):
                out_z[j] = r
        else:
            res = model(x, pad, ctx).cpu().numpy()
            for j, r in zip(idx, res, strict=True):
                out_lg[j] = r
    if return_both:
        return np.stack(out_lg), np.stack(out_z)
    return np.stack(out_z if embed else out_lg)


@torch.inference_mode()
def predict_image(
    model: TrafficImageCNN,
    rasters: np.ndarray,
    series: np.ndarray,
    batch_size: int = 64,
    embed: bool = False,
    return_both: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Logits, embeddings, or ``(logits, z_img)`` from ``TrafficImageCNN``."""
    model.eval()
    n = len(rasters)
    if n == 0:
        n_cls, d = int(model.arch["n_classes"]), int(model.arch["d_model"])
        empty_lg = np.zeros((0, n_cls), dtype=np.float32)
        empty_z = np.zeros((0, d), dtype=np.float32)
        return (empty_lg, empty_z) if return_both else (empty_z if embed else empty_lg)
    lg_parts, z_parts = [], []
    for i in range(0, n, batch_size):
        r = torch.from_numpy(np.ascontiguousarray(rasters[i: i + batch_size], dtype=np.float32))
        s = torch.from_numpy(np.ascontiguousarray(series[i: i + batch_size], dtype=np.float32))
        if return_both:
            lg, z, _ = model.forward_with_embed(r, s)
            lg_parts.append(lg.cpu().numpy())
            z_parts.append(z.cpu().numpy())
        elif embed:
            z_parts.append(model.embed(r, s).cpu().numpy())
        else:
            lg_parts.append(model(r, s).cpu().numpy())
    if return_both:
        return np.concatenate(lg_parts, axis=0), np.concatenate(z_parts, axis=0)
    return np.concatenate(z_parts if embed else lg_parts, axis=0)


# ---------------------------------------------------------------- Tier-1 trainer


def train_tier1(
    cfg: Config,
    epochs: int | None = None,
    seed: int | None = None,
    release: bool = True,
) -> Path:
    """Train Tier1MLP binary attack-recall screener on registered ``windows`` (Invariant I2 enforced)."""
    t1c = cfg.tier1
    s = cfg.seed if seed is None else int(seed)
    make_repeatable(s, cfg.threads)
    tr = load_windows(cfg, ("train",), purpose="train-tier1")
    Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger).require("windows", tr.meta["window_id"].to_list())
    va = load_windows(cfg, ("val",), purpose="val-tier1")

    tr_peaks = tr.meta["periodicity_peak"].to_numpy().astype(np.float32) if "periodicity_peak" in tr.meta.columns else None
    va_peaks = va.meta["periodicity_peak"].to_numpy().astype(np.float32) if "periodicity_peak" in va.meta.columns else None
    x_tr = extract_tier1_features(tr.events, tr.context, tr_peaks)
    x_va = extract_tier1_features(va.events, va.context, va_peaks)
    y_tr = (tr.y != 0).astype(np.float32)
    y_va = (va.y != 0).astype(np.float32)

    h1 = t1c.hidden_dims[0] if len(t1c.hidden_dims) >= 1 else 256
    h2 = t1c.hidden_dims[1] if len(t1c.hidden_dims) >= 2 else 128
    model = Tier1MLP(n_in=x_tr.shape[1], hidden1=h1, hidden2=h2, dropout=t1c.dropout)
    model.set_normaliser(x_tr.mean(0), x_tr.std(0))

    pos_weight = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1.0)], dtype=torch.float32)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=t1c.lr, weight_decay=t1c.weight_decay)
    n_epochs = epochs or t1c.epochs
    rng = np.random.default_rng(s)
    log = RunLog(cfg, f"tier1_s{s}", {"seed": s, "epochs": n_epochs, "lr": t1c.lr})
    ckpt_dir = cfg.paths.checkpoints / "tier1" / f"seed{s}"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    best, best_path = -1.0, None

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(x_tr))
        total_loss, seen = 0.0, 0
        for i in range(0, len(perm), t1c.batch_size):
            idx = perm[i: i + t1c.batch_size]
            logits = model(torch.from_numpy(x_tr[idx]))
            loss = loss_fn(logits, torch.from_numpy(y_tr[idx]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += float(loss.item()) * len(idx)
            seen += len(idx)
        model.eval()
        with torch.inference_mode():
            va_probs = torch.sigmoid(model(torch.from_numpy(x_va))).cpu().numpy()
        auroc = float(roc_auc_score(y_va, va_probs)) if len(np.unique(y_va)) == 2 else 0.5
        log.row(epoch, {"epoch": epoch, "step": epoch, "train_loss": total_loss / max(seen, 1),
                        "val_auroc": auroc, "seconds": time.time() - t0})
        path = ckpt_dir / f"epoch{epoch:02d}-valauroc-{auroc:.4f}.safetensors"
        model.save(path, {"epoch": epoch, "val_auroc": auroc, "config_hash": config_hash(cfg), "seed": s})
        if auroc > best:
            best, best_path = auroc, path

    assert best_path is not None
    log.finish({"best_val_auroc": best, "checkpoint": best_path.as_posix()})
    if release:
        _release(cfg, "tier1", best_path, [best_path, best_path.with_suffix(".json")], {"val_auroc": float(best)})
        return cfg.paths.checkpoints / "release" / "tier1" / best_path.name
    return best_path


# ---------------------------------------------------------------- SSL pretraining


def train_ssl(
    cfg: Config,
    epochs: int | None = None,
    seed: int | None = None,
    model_kind: str = "conn",
) -> Path:
    """Run unlabelled SSL pretraining (MEM for ConnTransformer or Masked Patch for TrafficImageCNN)."""
    s = cfg.seed if seed is None else int(seed)
    make_repeatable(s, cfg.threads)
    tr = load_windows(cfg, ("train",), purpose=f"ssl-{model_kind}")
    wids = tr.meta["window_id"].to_list()
    names = classes(cfg)
    if model_kind == "conn":
        model = ConnTransformer.from_config(cfg.scratch, tr.events[0].shape[1], len(CONTEXT), len(names), cfg.data.max_events)
        model.fit_normaliser(tr.events, tr.context, sd_floor=cfg.scratch.sd_floor)
        out = cfg.paths.checkpoints / "ssl" / f"conn_mem_seed{s}.safetensors"
        pretrain_conn_mem(
            cfg, model, tr.events, tr.context, wids, y=None,
            epochs=epochs or cfg.scratch.ssl_epochs,
            mask_prob=cfg.scratch.ssl_mask_prob,
            seed=s, out_path=out,
        )
        return out
    if model_kind == "image":
        rasters, _, _ = _load_images_for_ws(cfg, tr)
        model_img = TrafficImageCNN(n_classes=len(names), d_model=cfg.traffic_image.d_embed, dropout=cfg.traffic_image.dropout)
        out = cfg.paths.checkpoints / "ssl" / f"image_patch_seed{s}.safetensors"
        pretrain_image_masked_patch(
            cfg, model_img, rasters, wids, y=None,
            epochs=epochs or 8, seed=s, out_path=out,
        )
        return out
    raise ValueError(f"unknown SSL model_kind={model_kind!r}")


# ---------------------------------------------------------------- ConnTransformer trainer


def train_conn(
    cfg: Config,
    epochs: int | None = None,
    seed: int | None = None,
    *,
    ssl_init: Path | None = None,
    tau_la: float | None = None,
    supcon_weight: float | None = None,
    lr_override: float | None = None,
    event_dropout_override: float | None = None,
    use_swa: bool = True,
    optimizer_name: str = "adamw",
    log_name: str = "conn",
    release: bool = True,
    train_ws: WindowSet | None = None,
    val_ws: WindowSet | None = None,
) -> Path:
    """Train ConnTransformer (window-weighted continuous normalizer, LA-CE + SupCon, cosine + SWA)."""
    sc = cfg.scratch
    s = cfg.seed if seed is None else int(seed)
    make_repeatable(s, cfg.threads)
    names = classes(cfg)
    tr = train_ws if train_ws is not None else load_windows(cfg, ("train",), purpose="train")
    Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger).require("windows", tr.meta["window_id"].to_list())
    va = val_ws if val_ws is not None else load_windows(cfg, ("val",), purpose="early-stopping")
    if (tr.y == UNKNOWN).any():
        raise ValueError("train split contains windows outside the known classes")

    model = ConnTransformer.from_config(sc, tr.events[0].shape[1], len(CONTEXT), len(names), cfg.data.max_events)
    if ssl_init is not None and ssl_init.exists():
        model.load_state_dict(load_file(str(ssl_init)), strict=True)
        logger.bind(ssl_init=ssl_init.as_posix()).info("loaded SSL MEM weights into ConnTransformer")
    model.fit_normaliser(tr.events, tr.context, sd_floor=sc.sd_floor)

    counts = np.bincount(tr.y, minlength=len(names)).astype(np.float64)
    priors = np.maximum(counts, 1.0) / max(counts.sum(), 1.0)
    log_prior_np = np.log(priors)
    log_prior_t = torch.tensor(log_prior_np, dtype=torch.float32)

    eff_tau_la = sc.tau_la if tau_la is None else float(tau_la)
    eff_supcon = sc.supcon_weight if supcon_weight is None else float(supcon_weight)
    eff_lr = sc.lr if lr_override is None else float(lr_override)
    eff_drop = sc.event_dropout if event_dropout_override is None else float(event_dropout_override)

    # Enforce w_k = 1 whenever tau_la > 0 (Spec §5.2, I6).
    if eff_tau_la > 0.0:
        weights_np = np.ones(len(names), dtype=np.float64)
        weights_t = None
    elif sc.class_balance:
        weights_np = counts.sum() / (len(names) * np.maximum(counts, 1.0))
        weights_t = torch.tensor(weights_np, dtype=torch.float32)
    else:
        weights_np = np.ones(len(names), dtype=np.float64)
        weights_t = None

    if optimizer_name == "sgd":
        opt: torch.optim.Optimizer = torch.optim.SGD(
            model.parameters(), lr=eff_lr, momentum=0.9, weight_decay=sc.weight_decay,
        )
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=eff_lr, weight_decay=sc.weight_decay)

    n_epochs = epochs or sc.epochs
    steps_per_epoch = max(1, math.ceil(len(tr) / sc.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=eff_lr, total_steps=n_epochs * steps_per_epoch, pct_start=sc.warmup_frac,
        anneal_strategy="cos", final_div_factor=max(eff_lr / 1e-5, 1.0),
    )
    rng = np.random.default_rng(s)
    lengths = np.array([len(e) for e in tr.events])
    log = RunLog(cfg, log_name, {"seed": s, "tau_la": eff_tau_la, "supcon_weight": eff_supcon, "lr": eff_lr,
                                 "event_dropout": eff_drop, "use_swa": use_swa, "optimizer": optimizer_name})
    ckpt_dir = cfg.paths.checkpoints / log_name / f"seed{s}"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    known = va.y != UNKNOWN
    swa = SWAWeightAverager(model) if use_swa else None
    swa_start = max(1, int(math.ceil(n_epochs * sc.swa_start_frac)))
    min_ep = min(sc.min_epochs, n_epochs)

    best_sel, best_f1, best_path, stale = -1.0, -1.0, None, 0
    logger.bind(train=len(tr), val=len(va), classes=names, class_counts=counts.tolist(),
                tau_la=eff_tau_la, seed=s).info("conn training start")

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        total, n_seen = 0.0, 0
        for idx in _batches(lengths, sc.batch_size, rng):
            aug_pairs = [_augment_window(tr.events[i], tr.context[i], rng, sc.crop_min, eff_drop,
                                         cfg.data.window_seconds) for i in idx]
            ev_b = [p[0] for p in aug_pairs]
            ctx_b = np.stack([p[1] for p in aug_pairs], axis=0)
            x, pad, ctx = collate(ev_b, ctx_b, cfg.data.max_events)
            y_b = torch.from_numpy(tr.y[idx])
            logits_b, _, p_sup = model.forward_with_embed(x, pad, ctx)
            loss = logit_adjusted_ce(logits_b, y_b, log_prior_t, eff_tau_la, weights_t)
            if eff_supcon > 0.0:
                loss = loss + eff_supcon * supcon_loss(p_sup, y_b, sc.supcon_temp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), sc.grad_clip)
            opt.step()
            sched.step()
            total += float(loss.item()) * len(idx)
            n_seen += len(idx)

        if swa is not None and epoch >= swa_start:
            swa.update(model)

        logits = predict_conn(model, va)
        lk = torch.from_numpy(logits[known])
        val_loss = float(logit_adjusted_ce(lk, torch.from_numpy(va.y[known]), log_prior_t, eff_tau_la, weights_t).item()) \
            if known.any() else 0.0
        s_sel, f1, ood, ece_adj = _composite_selection_score(
            logits, va.y, len(names), log_prior_np, eff_tau_la, weights_np if eff_tau_la == 0.0 else None,
            cfg.evaluation.ece_bins,
        )
        pred = logits.argmax(1)
        row = {
            "epoch": epoch,
            "step": epoch * steps_per_epoch,
            "train_loss": total / max(n_seen, 1),
            "val_loss": val_loss,
            "val_macro_f1": float(f1),
            "val_accuracy": float((pred[known] == va.y[known]).mean()) if known.any() else 0.0,
            "val_unknown_auroc_msp": float(ood),
            "val_ece_adj": float(ece_adj),
            "val_selection_score": float(s_sel),
            "lr": float(sched.get_last_lr()[0]),
            "seconds": time.time() - t0,
        }
        log.row(epoch, row)
        path = ckpt_dir / f"epoch{epoch:02d}-valf1-{f1:.4f}.safetensors"
        model.save(path, {
            "classes": names, "features": event_feature_names(), "context": list(CONTEXT),
            "epoch": epoch, "val_macro_f1": float(f1), "config_hash": config_hash(cfg),
            "seed": s, "tau_la": eff_tau_la, "log_prior": log_prior_np.tolist(),
            "class_weights": weights_np.tolist(), "val_selection_score": float(s_sel),
        })
        if s_sel > best_sel:
            best_sel, best_f1, best_path, stale = s_sel, f1, path, 0
        else:
            stale += 1
            if epoch >= min_ep and stale >= sc.patience:
                logger.bind(epoch=epoch, best_sel=round(best_sel, 4)).info("early stopping")
                break

    # Evaluate SWA-averaged weights and prefer them if they beat or tie the best single epoch.
    if swa is not None and swa.count >= 2:
        swa.apply_to(model)
        logits_swa = predict_conn(model, va)
        s_swa, f1_swa, ood_swa, ece_swa = _composite_selection_score(
            logits_swa, va.y, len(names), log_prior_np, eff_tau_la, weights_np if eff_tau_la == 0.0 else None,
            cfg.evaluation.ece_bins,
        )
        swa_path = ckpt_dir / f"epoch{n_epochs:02d}-swa-valf1-{f1_swa:.4f}.safetensors"
        model.save(swa_path, {
            "classes": names, "features": event_feature_names(), "context": list(CONTEXT),
            "epoch": n_epochs, "val_macro_f1": float(f1_swa), "config_hash": config_hash(cfg),
            "seed": s, "tau_la": eff_tau_la, "log_prior": log_prior_np.tolist(),
            "class_weights": weights_np.tolist(), "val_selection_score": float(s_swa),
        })
        if s_swa >= best_sel:
            best_sel, best_f1, best_path = s_swa, f1_swa, swa_path
            logger.bind(swa_sel=round(s_swa, 4), swa_f1=round(f1_swa, 4), swa_ood=round(ood_swa, 4),
                        swa_ece=round(ece_swa, 4)).info("SWA checkpoint selected")

    assert best_path is not None
    log.finish({"best_val_selection_score": best_sel, "best_val_macro_f1": best_f1, "checkpoint": best_path.as_posix()})
    if release:
        _release(
            cfg, "conn", best_path, [best_path, best_path.with_suffix(".json")],
            {"val_macro_f1": float(best_f1), "val_selection_score": float(best_sel)},
        )
        return cfg.paths.checkpoints / "release" / "conn" / best_path.name
    return best_path


# ---------------------------------------------------------------- TrafficImageCNN trainer (Modality 3)


def train_image(
    cfg: Config,
    epochs: int | None = None,
    seed: int | None = None,
    *,
    ssl_init: Path | None = None,
    tau_la: float | None = None,
    supcon_weight: float | None = None,
    use_swa: bool = True,
    log_name: str = "image",
    release: bool = True,
    train_ws: WindowSet | None = None,
    val_ws: WindowSet | None = None,
) -> Path:
    """Independently train Dual-Branch TrafficImageCNN (Modality 3) on registered ``windows`` (Stage 1)."""
    ic = cfg.traffic_image
    s = cfg.seed if seed is None else int(seed)
    make_repeatable(s, cfg.threads)
    names = classes(cfg)
    tr = train_ws if train_ws is not None else load_windows(cfg, ("train",), purpose="train-image")
    Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger).require("windows", tr.meta["window_id"].to_list())
    va = val_ws if val_ws is not None else load_windows(cfg, ("val",), purpose="val-image")
    r_tr, s_tr, _ = _load_images_for_ws(cfg, tr)
    r_va, s_va, _ = _load_images_for_ws(cfg, va)

    model = TrafficImageCNN(n_classes=len(names), d_model=ic.d_embed, dropout=ic.dropout)
    if ssl_init is not None and ssl_init.exists():
        model.load_state_dict(load_file(str(ssl_init)), strict=True)

    counts = np.bincount(tr.y, minlength=len(names)).astype(np.float64)
    priors = np.maximum(counts, 1.0) / max(counts.sum(), 1.0)
    log_prior_np = np.log(priors)
    log_prior_t = torch.tensor(log_prior_np, dtype=torch.float32)
    eff_tau_la = ic.tau_la if tau_la is None else float(tau_la)
    eff_supcon = ic.supcon_weight if supcon_weight is None else float(supcon_weight)

    opt = torch.optim.AdamW(model.parameters(), lr=ic.lr, weight_decay=ic.weight_decay)
    n_epochs = epochs or ic.epochs
    steps_per_epoch = max(1, math.ceil(len(tr) / ic.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=ic.lr, total_steps=n_epochs * steps_per_epoch, pct_start=0.1,
        anneal_strategy="cos", final_div_factor=max(ic.lr / 1e-5, 1.0),
    )
    rng = np.random.default_rng(s)
    log = RunLog(cfg, log_name, {"seed": s, "tau_la": eff_tau_la, "supcon_weight": eff_supcon})
    ckpt_dir = cfg.paths.checkpoints / log_name / f"seed{s}"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    swa = SWAWeightAverager(model) if use_swa else None
    swa_start = max(1, int(math.ceil(n_epochs * ic.swa_start_frac)))
    known = va.y != UNKNOWN
    best_sel, best_f1, best_path = -1.0, -1.0, None

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(tr))
        total, n_seen = 0.0, 0
        for i in range(0, len(perm), ic.batch_size):
            idx = perm[i: i + ic.batch_size]
            rb = torch.from_numpy(r_tr[idx])
            sb = torch.from_numpy(s_tr[idx])
            yb = torch.from_numpy(tr.y[idx])
            lg, _, p_sup = model.forward_with_embed(rb, sb)
            loss = logit_adjusted_ce(lg, yb, log_prior_t, eff_tau_la, None)
            if eff_supcon > 0.0:
                loss = loss + eff_supcon * supcon_loss(p_sup, yb, ic.supcon_temp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), ic.grad_clip)
            opt.step()
            sched.step()
            total += float(loss.item()) * len(idx)
            n_seen += len(idx)

        if swa is not None and epoch >= swa_start:
            swa.update(model)

        logits = predict_image(model, r_va, s_va)
        val_loss = float(logit_adjusted_ce(torch.from_numpy(logits[known]), torch.from_numpy(va.y[known]),
                                           log_prior_t, eff_tau_la, None).item()) if known.any() else 0.0
        s_sel, f1, ood, ece_adj = _composite_selection_score(
            logits, va.y, len(names), log_prior_np, eff_tau_la, None, cfg.evaluation.ece_bins,
        )
        log.row(epoch, {
            "epoch": epoch, "step": epoch * steps_per_epoch, "train_loss": total / max(n_seen, 1),
            "val_loss": val_loss, "val_macro_f1": f1, "val_unknown_auroc_msp": ood,
            "val_ece_adj": ece_adj, "val_selection_score": s_sel, "seconds": time.time() - t0,
        })
        path = ckpt_dir / f"epoch{epoch:02d}-valf1-{f1:.4f}.safetensors"
        model.save(path, {
            "classes": names, "epoch": epoch, "val_macro_f1": float(f1), "config_hash": config_hash(cfg),
            "seed": s, "tau_la": eff_tau_la, "log_prior": log_prior_np.tolist(),
            "class_weights": [1.0] * len(names), "val_selection_score": float(s_sel),
        })
        if s_sel > best_sel:
            best_sel, best_f1, best_path = s_sel, f1, path

    if swa is not None and swa.count >= 2:
        swa.apply_to(model)
        logits_swa = predict_image(model, r_va, s_va)
        s_swa, f1_swa, _, _ = _composite_selection_score(
            logits_swa, va.y, len(names), log_prior_np, eff_tau_la, None, cfg.evaluation.ece_bins,
        )
        swa_path = ckpt_dir / f"epoch{n_epochs:02d}-swa-valf1-{f1_swa:.4f}.safetensors"
        model.save(swa_path, {
            "classes": names, "epoch": n_epochs, "val_macro_f1": float(f1_swa), "config_hash": config_hash(cfg),
            "seed": s, "tau_la": eff_tau_la, "log_prior": log_prior_np.tolist(),
            "class_weights": [1.0] * len(names), "val_selection_score": float(s_swa),
        })
        if s_swa >= best_sel:
            best_sel, best_f1, best_path = s_swa, f1_swa, swa_path

    assert best_path is not None
    log.finish({"best_val_selection_score": best_sel, "best_val_macro_f1": best_f1, "checkpoint": best_path.as_posix()})
    if release:
        _release(
            cfg, "image", best_path, [best_path, best_path.with_suffix(".json")],
            {"val_macro_f1": float(best_f1), "val_selection_score": float(best_sel)},
        )
        return cfg.paths.checkpoints / "release" / "image" / best_path.name
    return best_path


# ---------------------------------------------------------------- ModernBERT+LoRA string trainer


def train_text(
    cfg: Config,
    epochs: int | None = None,
    seed: int | None = None,
    *,
    lora_r: int | None = None,
    lr_override: float | None = None,
    max_hard_negs: int | None = None,
    log_name: str = "text",
    release: bool = True,
) -> Path:
    """Fine-tune ModernBERT-base + LoRA strictly on the registered ``strings`` + ``hard_neg_strings`` corpus."""
    from trilens.models.text import build_lora, load_tokenizer, save_lora, score_strings

    ft = cfg.finetune
    s = cfg.seed if seed is None else int(seed)
    make_repeatable(s, cfg.threads)
    sset = pl.read_parquet(cfg.paths.processed / "strings.parquet")
    tr = sset.filter(pl.col("split") == "train").sort("id")
    if max_hard_negs is not None and "source" in tr.columns:
        non_hn = tr.filter(pl.col("source") != "hard_neg")
        hn = tr.filter(pl.col("source") == "hard_neg").head(max_hard_negs)
        tr = pl.concat([non_hn, hn]).sort("id")
    va = sset.filter(pl.col("split") == "val").sort("id")
    _require_string_ledger(cfg, tr)

    tok = load_tokenizer(ft.base_dir)
    model = build_lora(ft, lora_r=lora_r)
    params = [p for p in model.parameters() if p.requires_grad]
    eff_lr = ft.lr if lr_override is None else float(lr_override)
    opt = torch.optim.AdamW(params, lr=eff_lr, weight_decay=ft.weight_decay)
    n_epochs = epochs or ft.epochs
    steps_per_epoch = max(1, math.ceil(tr.height / ft.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=eff_lr, total_steps=n_epochs * steps_per_epoch, pct_start=ft.warmup_frac,
    )
    eval_every = max(1, steps_per_epoch // ft.evals_per_epoch)
    rng = np.random.default_rng(s)
    texts, labels = tr["text"].to_list(), tr["label"].to_numpy()
    log = RunLog(cfg, log_name, {"seed": s, "lora_r": lora_r or ft.lora_r, "lr": eff_lr,
                                 "train_items": tr.height, "max_hard_negs": max_hard_negs})
    ckpt_dir = cfg.paths.checkpoints / log_name / f"seed{s}"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    best, best_dir, stale, step = -1.0, None, 0, 0
    running, seen, t0 = 0.0, 0, time.time()
    logger.bind(train=tr.height, val=va.height, trainable=sum(p.numel() for p in params), seed=s).info(
        "text training start"
    )

    for epoch in range(1, n_epochs + 1):
        perm = rng.permutation(tr.height)
        for b in range(steps_per_epoch):
            idx = perm[b * ft.batch_size: (b + 1) * ft.batch_size]
            model.train()
            enc = tok([texts[i] for i in idx], truncation=True, max_length=ft.max_length, padding=True,
                      return_tensors="pt")
            loss = F.cross_entropy(model(**enc).logits, torch.from_numpy(labels[idx]).long())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, ft.grad_clip)
            opt.step()
            sched.step()
            step += 1
            running += float(loss.item()) * len(idx)
            seen += len(idx)
            if step % eval_every and b != steps_per_epoch - 1:
                continue
            p = np.array(score_strings(model, tok, va["text"].to_list(), ft.max_length))
            y = va["label"].to_numpy()
            auroc = float(roc_auc_score(y, p))
            val_loss = float(-np.mean(y * np.log(np.clip(p, 1e-7, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-7, 1))))
            row = {
                "epoch": round(step / steps_per_epoch, 3), "step": step, "train_loss": running / max(seen, 1),
                "val_loss": val_loss, "val_auroc": auroc, "val_f1": float(f1_score(y, p >= 0.5)),
                "lr": float(sched.get_last_lr()[0]), "seconds": time.time() - t0,
            }
            log.row(step, row)
            running, seen, t0 = 0.0, 0, time.time()
            out = ckpt_dir / f"epoch{epoch:02d}-step{step:04d}-valauroc-{auroc:.4f}"
            save_lora(model, out)
            if auroc > best:
                best, best_dir, stale = auroc, out, 0
            else:
                stale += 1
        if stale >= ft.patience * ft.evals_per_epoch:
            logger.bind(epoch=epoch, best=best).info("early stopping")
            break

    assert best_dir is not None
    log.finish({"best_val_auroc": best, "checkpoint": best_dir.as_posix()})
    if release:
        _release(
            cfg, "text", best_dir,
            sorted(f for f in best_dir.iterdir() if f.suffix in (".json", ".safetensors")),
            {"val_auroc": best},
        )
        return cfg.paths.checkpoints / "release" / "text"
    return best_dir


# ---------------------------------------------------------------- Stage-2 DecoupledFusion + Dual-Mode kNN


def train_fusion(
    cfg: Config,
    epochs: int | None = None,
    seed: int | None = None,
    *,
    conn_model: ConnTransformer | None = None,
    image_model: TrafficImageCNN | None = None,
    z_text_tr: np.ndarray | None = None,
    z_text_va: np.ndarray | None = None,
    has_text_tr: np.ndarray | None = None,
    has_text_va: np.ndarray | None = None,
    log_name: str = "fusion",
    release: bool = True,
    train_ws: WindowSet | None = None,
    val_ws: WindowSet | None = None,
) -> Path:
    """Train Stage-2 DecoupledFusionModule on FROZEN Stage-1 embeddings and fit Dual-Mode Deep kNN bank."""
    fc = cfg.fusion
    s = cfg.seed if seed is None else int(seed)
    make_repeatable(s, cfg.threads)
    names = classes(cfg)
    tr = train_ws if train_ws is not None else load_windows(cfg, ("train",), purpose="train-fusion")
    Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger).require("windows", tr.meta["window_id"].to_list())
    va = val_ws if val_ws is not None else load_windows(cfg, ("val",), purpose="val-fusion")

    rel = cfg.paths.checkpoints / "release"
    if conn_model is None:
        manifest = ReleaseManifest.model_validate_json((rel / "manifest.json").read_text(encoding="utf-8"))
        assert manifest.conn is not None
        cf = next(f for f in manifest.conn.files if f.file.endswith(".safetensors"))
        conn_model, _ = ConnTransformer.load(rel / cf.file)
    if image_model is None:
        manifest = ReleaseManifest.model_validate_json((rel / "manifest.json").read_text(encoding="utf-8"))
        assert manifest.image is not None
        imf = next(f for f in manifest.image.files if f.file.endswith(".safetensors"))
        image_model, _ = TrafficImageCNN.load(rel / imf.file)

    # Hard anti-co-adaptation freeze + assertion BEFORE Stage 2 step 0!
    for m in (conn_model, image_model):
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    assert_encoders_frozen(conn_model, image_model)

    zc_tr = predict_conn(conn_model, tr, embed=True)
    zc_va = predict_conn(conn_model, va, embed=True)
    r_tr, s_tr, _ = _load_images_for_ws(cfg, tr)
    r_va, s_va, _ = _load_images_for_ws(cfg, va)
    zi_tr = predict_image(image_model, r_tr, s_tr, embed=True)
    zi_va = predict_image(image_model, r_va, s_va, embed=True)

    if z_text_tr is None or z_text_va is None:
        from trilens.pipeline.triage import Scorer

        scorer = Scorer(cfg, with_text=True, with_multimodal=False)
        if scorer.text is not None:
            for p in scorer.text.parameters():
                p.requires_grad_(False)
            assert_encoders_frozen(scorer.text)
        q_tr, _, zt_tr = scorer.string_scores_and_embed([list(x or []) for x in tr.meta["strings"].to_list()])
        q_va, _, zt_va = scorer.string_scores_and_embed([list(x or []) for x in va.meta["strings"].to_list()])
        ht_tr = ~np.isnan(q_tr)
        ht_va = ~np.isnan(q_va)
    else:
        zt_tr, zt_va = z_text_tr, z_text_va
        ht_tr = has_text_tr if has_text_tr is not None else (np.abs(zt_tr).sum(axis=1) > 0)
        ht_va = has_text_va if has_text_va is not None else (np.abs(zt_va).sum(axis=1) > 0)

    pres_tr = np.stack([np.ones(len(tr), dtype=bool), ht_tr.astype(bool), np.ones(len(tr), dtype=bool)], axis=1)
    pres_va = np.stack([np.ones(len(va), dtype=bool), ht_va.astype(bool), np.ones(len(va), dtype=bool)], axis=1)

    fusion = DecoupledFusionModule(
        d_conn=zc_tr.shape[1], d_text_raw=zt_tr.shape[1], d_img=zi_tr.shape[1],
        d_model=fc.d_model, n_layers=fc.n_layers, n_heads=fc.n_heads, ffn=fc.ffn,
        n_classes=len(names), dropout=fc.dropout, p_drop_text=fc.p_drop_text, p_drop_img=fc.p_drop_img,
    )
    counts = np.bincount(tr.y, minlength=len(names)).astype(np.float64)
    log_prior_np = np.log(np.maximum(counts, 1.0) / max(counts.sum(), 1.0))
    log_prior_t = torch.tensor(log_prior_np, dtype=torch.float32)

    opt = torch.optim.AdamW(fusion.parameters(), lr=fc.lr, weight_decay=fc.weight_decay)
    n_epochs = epochs or fc.epochs
    rng = np.random.default_rng(s)
    log = RunLog(cfg, log_name, {"seed": s, "tau_la": fc.tau_la, "p_drop_text": fc.p_drop_text,
                                 "p_drop_img": fc.p_drop_img})
    ckpt_dir = cfg.paths.checkpoints / log_name / f"seed{s}"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    best_sel, best_f1, best_path = -1.0, -1.0, None

    zc_va_t, zt_va_t, zi_va_t, p_va_t = (
        torch.from_numpy(zc_va), torch.from_numpy(zt_va), torch.from_numpy(zi_va), torch.from_numpy(pres_va),
    )

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        fusion.train()
        perm = rng.permutation(len(tr))
        total, n_seen = 0.0, 0
        for i in range(0, len(perm), fc.batch_size):
            idx = perm[i: i + fc.batch_size]
            lg, _ = fusion(
                torch.from_numpy(zc_tr[idx]),
                torch.from_numpy(zt_tr[idx]),
                torch.from_numpy(zi_tr[idx]),
                torch.from_numpy(pres_tr[idx]),
            )
            loss = logit_adjusted_ce(lg, torch.from_numpy(tr.y[idx]), log_prior_t, fc.tau_la, None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fusion.parameters(), 1.0)
            opt.step()
            total += float(loss.item()) * len(idx)
            n_seen += len(idx)
        fusion.eval()
        with torch.inference_mode():
            va_lg, _ = fusion(zc_va_t, zt_va_t, zi_va_t, p_va_t)
            va_lg_np = va_lg.cpu().numpy()
        s_sel, f1, ood, ece_adj = _composite_selection_score(
            va_lg_np, va.y, len(names), log_prior_np, fc.tau_la, None, cfg.evaluation.ece_bins,
        )
        log.row(epoch, {
            "epoch": epoch, "step": epoch, "train_loss": total / max(n_seen, 1),
            "val_macro_f1": f1, "val_unknown_auroc_msp": ood, "val_ece_adj": ece_adj,
            "val_selection_score": s_sel, "seconds": time.time() - t0,
        })
        path = ckpt_dir / f"epoch{epoch:02d}-valf1-{f1:.4f}.safetensors"
        fusion.save(path, {
            "classes": names, "epoch": epoch, "val_macro_f1": float(f1), "config_hash": config_hash(cfg),
            "seed": s, "tau_la": fc.tau_la, "log_prior": log_prior_np.tolist(),
            "class_weights": [1.0] * len(names), "val_selection_score": float(s_sel),
        })
        if s_sel > best_sel:
            best_sel, best_f1, best_path = s_sel, f1, path

    assert best_path is not None
    # Reload best fusion checkpoint and build Dual-Mode Deep kNN bank (native + text-dropped m=[1, 0, 1]!).
    best_fusion, _ = DecoupledFusionModule.load(best_path)
    with torch.inference_mode():
        _, zf_native = best_fusion(
            torch.from_numpy(zc_tr), torch.from_numpy(zt_tr), torch.from_numpy(zi_tr), torch.from_numpy(pres_tr),
        )
        zf_native_np = zf_native.cpu().numpy()
        zf_drop_np = None
        if fc.dual_mode_knn and ht_tr.any():
            idx_t = np.flatnonzero(ht_tr)
            pres_drop = np.stack([np.ones(len(idx_t), dtype=bool), np.zeros(len(idx_t), dtype=bool),
                                  np.ones(len(idx_t), dtype=bool)], axis=1)
            _, zf_drop = best_fusion(
                torch.from_numpy(zc_tr[idx_t]),
                torch.zeros((len(idx_t), zt_tr.shape[1]), dtype=torch.float32),
                torch.from_numpy(zi_tr[idx_t]),
                torch.from_numpy(pres_drop),
            )
            zf_drop_np = zf_drop.cpu().numpy()

    knn = DeepKNN(k=fc.knn_k, metric=fc.knn_metric).fit(zf_native_np, zf_drop_np)
    knn_path = ckpt_dir / "ood_knn_bank.npz"
    knn.save(knn_path)
    log.finish({
        "best_val_selection_score": best_sel, "best_val_macro_f1": best_f1,
        "knn_native": knn.n_native, "knn_text_dropped": knn.n_text_dropped,
    })
    if release:
        _release(
            cfg, "fusion", best_path,
            [best_path, best_path.with_suffix(".json"), knn_path, knn_path.with_suffix(".json")],
            {"val_macro_f1": float(best_f1), "val_selection_score": float(best_sel)},
        )
        return cfg.paths.checkpoints / "release" / "fusion" / best_path.name
    return best_path


# ---------------------------------------------------------------- Eff #5 compact MiniLM text trainer


def train_minilm_text(
    cfg: Config,
    epochs: int = 4,
    seed: int | None = None,
    lr: float = 2e-4,
    max_length: int = 64,
    out_path: Path | None = None,
) -> Path:
    """Fine-tune compact 22.7M ``all-MiniLM-L6-v2`` for Efficiency #5 using the SAME registered ``strings`` ledger."""
    from trilens.models.text import MiniLMTextClassifier, load_tokenizer

    s = cfg.seed if seed is None else int(seed)
    make_repeatable(s, cfg.threads)
    sset = pl.read_parquet(cfg.paths.processed / "strings.parquet")
    tr = sset.filter(pl.col("split") == "train").sort("id")
    va = sset.filter(pl.col("split") == "val").sort("id")
    _require_string_ledger(cfg, tr)

    minilm_dir = cfg.retrieval.model_dir
    tok = load_tokenizer(minilm_dir)
    model = MiniLMTextClassifier(minilm_dir)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(s)
    texts, labels = tr["text"].to_list(), tr["label"].to_numpy()
    va_texts, va_y = va["text"].to_list(), va["label"].to_numpy()
    bs = cfg.finetune.batch_size
    log = RunLog(cfg, f"minilm_text_s{s}", {"seed": s, "epochs": epochs, "lr": lr, "max_length": max_length})
    dest = out_path or (cfg.paths.checkpoints / "ablations" / "eff5_minilm_text.safetensors")
    best = -1.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(texts))
        total, seen = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i: i + bs]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=max_length, padding=True, return_tensors="pt")
            logits, _ = model(enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids"))
            loss = F.cross_entropy(logits, torch.from_numpy(labels[idx]).long())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item()) * len(idx)
            seen += len(idx)
        model.eval()
        probs = []
        with torch.inference_mode():
            for i in range(0, len(va_texts), 64):
                enc = tok(va_texts[i: i + 64], truncation=True, max_length=max_length, padding=True, return_tensors="pt")
                lg, _ = model(enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids"))
                probs.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
        p = np.concatenate(probs)
        auroc = float(roc_auc_score(va_y, p))
        log.row(epoch, {"epoch": epoch, "step": epoch, "train_loss": total / max(seen, 1),
                        "val_auroc": auroc, "val_f1": float(f1_score(va_y, p >= 0.5)), "seconds": time.time() - t0})
        if auroc > best:
            best = auroc
            model.save(dest)

    log.finish({"best_val_auroc": best, "checkpoint": dest.as_posix()})
    return dest


# ---------------------------------------------------------------- multi-seed & OFAT sweep orchestration


def train_multiseed(cfg: Config) -> Path:
    """Run all configured scratch (5) & LoRA (3) seeds resumably and write ``experiments/multiseed_summary.csv``."""
    rows: list[dict[str, object]] = []
    for s in cfg.scratch_seeds:
        ssl_ckpt = cfg.paths.checkpoints / "ssl" / f"conn_mem_seed{s}.safetensors"
        if not ssl_ckpt.exists():
            train_ssl(cfg, seed=s, model_kind="conn")
        conn_ckpt = train_conn(cfg, seed=s, ssl_init=ssl_ckpt, log_name=f"conn_s{s}", release=False)
        conn_meta = json.loads(conn_ckpt.with_suffix(".json").read_text(encoding="utf-8"))
        img_ckpt = train_image(cfg, seed=s, log_name=f"image_s{s}", release=False)
        img_meta = json.loads(img_ckpt.with_suffix(".json").read_text(encoding="utf-8"))
        t1_ckpt = train_tier1(cfg, seed=s, release=False)
        t1_meta = json.loads(t1_ckpt.with_suffix(".json").read_text(encoding="utf-8"))
        rows.append({
            "model": "conn", "seed": s, "val_macro_f1": conn_meta["val_macro_f1"],
            "val_selection_score": conn_meta.get("val_selection_score", conn_meta["val_macro_f1"]),
            "checkpoint": conn_ckpt.as_posix(),
        })
        rows.append({
            "model": "image", "seed": s, "val_macro_f1": img_meta["val_macro_f1"],
            "val_selection_score": img_meta.get("val_selection_score", img_meta["val_macro_f1"]),
            "checkpoint": img_ckpt.as_posix(),
        })
        rows.append({
            "model": "tier1", "seed": s, "val_macro_f1": t1_meta["val_auroc"],
            "val_selection_score": t1_meta["val_auroc"],
            "checkpoint": t1_ckpt.as_posix(),
        })

    for s in cfg.finetune_seeds:
        txt_dir = train_text(cfg, seed=s, log_name=f"text_s{s}", release=False)
        rows.append({"model": "text", "seed": s, "val_macro_f1": float("nan"),
                     "val_selection_score": float("nan"), "checkpoint": txt_dir.as_posix()})

    out = cfg.paths.experiments / "multiseed_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(out)
    return out


def run_ofat_sweeps(cfg: Config, seed: int = 7) -> Path:
    """Execute Spec §7.2 OFAT sweeps on ``train + val`` and log structured manifests to ``experiments/sweeps/``."""
    sweep_dir = cfg.paths.experiments / "sweeps"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    conn_grid = [
        ("anchor_adamw_3e-4_la1_sup01_swa", {"lr_override": 3e-4, "tau_la": 1.0, "supcon_weight": 0.1, "use_swa": True}),
        ("lr_1e-4", {"lr_override": 1e-4}),
        ("lr_6e-4", {"lr_override": 6e-4}),
        ("opt_sgd_1e-2", {"optimizer_name": "sgd", "lr_override": 1e-2}),
        ("loss_la0_unweighted", {"tau_la": 0.0}),
        ("loss_la05", {"tau_la": 0.5}),
        ("loss_nosupcon", {"supcon_weight": 0.0}),
        ("aug_drop00", {"event_dropout_override": 0.0}),
        ("aug_drop02", {"event_dropout_override": 0.2}),
        ("reg_noswa", {"use_swa": False}),
    ]
    conn_results = []
    for name, kw in conn_grid:
        ckpt = train_conn(cfg, seed=seed, log_name=f"sweep_conn_{name}", release=False, **kw)
        meta = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
        conn_results.append({"name": name, "params": kw, "val_macro_f1": meta["val_macro_f1"],
                             "val_selection_score": meta.get("val_selection_score"), "checkpoint": ckpt.as_posix()})
    out_conn = sweep_dir / "conn_ofat.json"
    write_json(out_conn, {"seed": seed, "runs": conn_results})
    return out_conn
