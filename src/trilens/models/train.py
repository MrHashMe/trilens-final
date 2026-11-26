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

from trilens.data.dataset import (
    UNKNOWN,
    WindowSet,
    augment_raster_dns_drop,
    augment_with_context,
    classes,
    collate,
    has_min_non_dns_events,
    load_windows,
)
from trilens.data.fetch import sha256_file
from trilens.data.ledger import Ledger
from trilens.data.traffic_image import load_traffic_images
from trilens.data.windows import CONTEXT, LOG_DT_IDX, REL_T_IDX, event_feature_names
from trilens.evaluation.calibration import ece_table, softmax
from trilens.models.conn import ConnTransformer
from trilens.models.fusion import DecoupledFusionModule, JointFusionAblation, assert_encoders_frozen
from trilens.models.image import TrafficImageCNN
from trilens.models.ood import DeepKNN, stage1_concat_embeddings
from trilens.models.ssl import (
    SWAWeightAverager,
    focal_loss,
    logit_adjusted_ce,
    pretrain_conn_mem,
    pretrain_image_masked_patch,
    supcon_loss,
)
from trilens.models.tier1 import Tier1MLP, detect_outbound_upload_nodns, extract_tier1_features
from trilens.utils.config import Config, config_hash
from trilens.utils.provenance import ReleaseEntry, ReleaseFile, ReleaseManifest, git_sha, stamp, write_json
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
            w = csv.DictWriter(fh, fieldnames=list(rounded), lineterminator="\n")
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
    manifest = (
        ReleaseManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else ReleaseManifest()
    )
    copied = []
    sub = rel / key
    shutil.rmtree(sub, ignore_errors=True)
    sub.mkdir(parents=True)
    for f in files:
        dest = sub / f.name
        shutil.copy2(f, dest)
        copied.append(ReleaseFile(file=dest.relative_to(rel).as_posix(), sha256=sha256_file(dest)))
    entry = ReleaseEntry(
        selected_from=src.as_posix(),
        files=copied,
        validation=metric,
        git_sha=git_sha(),
        config_hash=config_hash(cfg),
    )
    write_json(
        manifest_path,
        ReleaseManifest.model_validate({**manifest.model_dump(), key: entry.model_dump()}).model_dump(
            mode="json", exclude_none=True
        ),
    )
    logger.bind(
        key=key, selected_from=src.as_posix(), files=[c.file for c in copied], validation=metric
    ).info("checkpoint released")


def _batches(lengths: np.ndarray, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Shuffled batches of similar length (sort inside chunks of 20 batches) to limit padding."""
    perm = rng.permutation(len(lengths))
    chunk = batch_size * 20
    out = []
    for i in range(0, len(perm), chunk):
        part = perm[i : i + chunk]
        part = part[np.argsort(lengths[part], kind="stable")]
        out += [part[j : j + batch_size] for j in range(0, len(part), batch_size)]
    return [out[i] for i in rng.permutation(len(out))]


def _augment_window(
    ev: np.ndarray,
    ctx: np.ndarray,
    rng: np.random.Generator,
    crop_min: float,
    dropout: float,
    window_seconds: int = 300,
    has_dns_drop_prob: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Augment event matrix AND recompute scaled ``log_events``, ``log_span_s``, and ``log_strings`` on-the-fly."""
    return augment_with_context(
        ev,
        ctx,
        rng,
        crop_min,
        dropout,
        has_dns_drop_prob=has_dns_drop_prob,
        window_seconds=float(window_seconds),
        log_dt_idx=LOG_DT_IDX,
        rel_t_idx=REL_T_IDX,
    )


def _composite_selection_score(
    logits: np.ndarray,
    y: np.ndarray,
    n_classes: int,
    log_prior: np.ndarray,
    tau_la: float,
    class_weights: np.ndarray | None,
    ece_bins: int = 15,
    present_classes: list[int] | None = None,
) -> tuple[float, float, float, float]:
    """Compute ``(S_sel, val_macro_f1, val_ood_auroc, val_ece_adj)`` using exact prior-shift recovery (Spec §5.1)."""
    known = y != UNKNOWN
    z_adj = logits.astype(np.float64).copy()
    if tau_la > 0.0:
        z_adj = z_adj + float(tau_la) * log_prior[None, :]
    elif class_weights is not None:
        z_adj = z_adj - np.log(np.maximum(class_weights, 1e-12))[None, :]
    if present_classes is not None and len(present_classes) < n_classes:
        absent = [c for c in range(n_classes) if c not in present_classes]
        z_adj[:, absent] = -1e9
    probs = softmax(z_adj, 1.0)
    pred = probs.argmax(1)
    eval_labels = present_classes if present_classes is not None else list(range(n_classes))
    f1 = (
        float(f1_score(y[known], pred[known], average="macro", labels=eval_labels, zero_division=0))
        if known.any()
        else 0.0
    )
    msp = probs.max(1)
    ood = float(roc_auc_score((~known).astype(int), -msp)) if (~known).any() and known.any() else 0.5
    if known.any():
        ece, _ = ece_table(msp[known], pred[known] == y[known], ece_bins, "width")
    else:
        ece = 0.0
    s_sel = 0.45 * f1 + 0.35 * ood + 0.20 * (1.0 - float(ece))
    return float(s_sel), f1, ood, float(ece)


def _class_log_priors(counts: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Compute log-priors over present classes (absent LOFO classes receive -20.0 so they steal zero mass)."""
    present = [int(i) for i, c in enumerate(counts) if c > 0]
    total = max(float(counts.sum()), 1.0)
    lp = np.full(len(counts), -20.0, dtype=np.float64)
    for c in present:
        lp[c] = float(np.log(counts[c] / total))
    return lp, present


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


def _refresh_bn_stats(
    model: TrafficImageCNN, rasters: np.ndarray, series: np.ndarray, batch_size: int = 64
) -> None:
    """Refresh BatchNorm2d running mean/var after SWA weight averaging."""
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.reset_running_stats()
    model.train()
    with torch.no_grad():
        for i in range(0, len(rasters), batch_size):
            r = torch.from_numpy(np.ascontiguousarray(rasters[i : i + batch_size], dtype=np.float32))
            s = torch.from_numpy(np.ascontiguousarray(series[i : i + batch_size], dtype=np.float32))
            model(r, s)
    model.eval()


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
        idx = order[i : i + batch_size]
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
        r = torch.from_numpy(np.ascontiguousarray(rasters[i : i + batch_size], dtype=np.float32))
        s = torch.from_numpy(np.ascontiguousarray(series[i : i + batch_size], dtype=np.float32))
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


def _adamw_param_groups(
    model: torch.nn.Module,
    weight_decay: float,
    no_decay_tokens: tuple[str, ...] = ("bias", "norm", "bn", "asym_skip", "ext_asym_skip"),
) -> list[dict[str, object]]:
    """Decoupled AdamW param groups keeping biases, norms, and OOD asymmetry skips free of weight decay."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        lname = name.lower()
        if p.ndim <= 1 or any(tok in lname for tok in no_decay_tokens):
            no_decay.append(p)
        else:
            decay.append(p)
    groups: list[dict[str, object]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


# ---------------------------------------------------------------- Tier-1 trainer


def train_tier1(
    cfg: Config,
    epochs: int | None = None,
    seed: int | None = None,
    release: bool = True,
    *,
    log_name: str | None = None,
    train_ws: WindowSet | None = None,
    val_ws: WindowSet | None = None,
) -> Path:
    """Train Tier1MLP binary attack-recall screener on registered ``windows`` (Invariant I2 enforced)."""
    t1c = cfg.tier1
    s = cfg.seed if seed is None else int(seed)
    make_repeatable(s, cfg.threads)
    tr = train_ws if train_ws is not None else load_windows(cfg, ("train",), purpose="train-tier1")
    Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger).require("windows", tr.meta["window_id"].to_list())
    va = val_ws if val_ws is not None else load_windows(cfg, ("val",), purpose="val-tier1")

    tr_peaks = (
        tr.meta["periodicity_peak"].to_numpy().astype(np.float32)
        if "periodicity_peak" in tr.meta.columns
        else None
    )
    va_peaks = (
        va.meta["periodicity_peak"].to_numpy().astype(np.float32)
        if "periodicity_peak" in va.meta.columns
        else None
    )
    x_tr = extract_tier1_features(tr.events, tr.context, tr_peaks)
    x_va = extract_tier1_features(va.events, va.context, va_peaks)
    y_tr = (tr.y != 0).astype(np.float32)
    y_va = (va.y != 0).astype(np.float32)

    # Precompute DNS-dropped copies of eligible train windows for P1/DoH invariance (strictly same train IDs).
    eff_dns_drop = float(getattr(cfg.data, "has_dns_drop_prob", 0.0))
    dns_elig = has_min_non_dns_events(tr.events) if eff_dns_drop > 0.0 else np.zeros(len(tr), dtype=bool)
    x_tr_nodns: np.ndarray | None = None
    if dns_elig.any():
        rng_d = np.random.default_rng(s + 313)
        ev_nd: list[np.ndarray] = []
        ctx_nd = tr.context.copy()
        for i in range(len(tr)):
            if dns_elig[i]:
                e_d, c_d = augment_with_context(
                    tr.events[i],
                    tr.context[i],
                    rng_d,
                    1.0,
                    0.0,
                    has_dns_drop_prob=1.0,
                    window_seconds=float(cfg.data.window_seconds),
                    log_dt_idx=LOG_DT_IDX,
                    rel_t_idx=REL_T_IDX,
                )
                ev_nd.append(e_d)
                ctx_nd[i] = c_d
            else:
                ev_nd.append(tr.events[i])
        x_tr_nodns = extract_tier1_features(ev_nd, ctx_nd, tr_peaks)

    h1 = t1c.hidden_dims[0] if len(t1c.hidden_dims) >= 1 else 256
    h2 = t1c.hidden_dims[1] if len(t1c.hidden_dims) >= 2 else 128
    eff_drop = max(float(t1c.dropout), 0.20)
    eff_wd = max(float(t1c.weight_decay), 0.05)
    model = Tier1MLP(n_in=x_tr.shape[1], hidden1=h1, hidden2=h2, dropout=eff_drop)
    model.set_normaliser(x_tr.mean(0), x_tr.std(0))

    pos_weight = torch.tensor([(y_tr == 0).sum() / max((y_tr == 1).sum(), 1.0)], dtype=torch.float32)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(_adamw_param_groups(model, eff_wd), lr=t1c.lr)
    n_epochs = epochs or t1c.epochs
    steps_per_epoch = max(1, math.ceil(len(x_tr) / t1c.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=t1c.lr,
        total_steps=n_epochs * steps_per_epoch,
        pct_start=0.15,
        anneal_strategy="cos",
        final_div_factor=max(t1c.lr / 1e-5, 1.0),
    )
    rng = np.random.default_rng(s)
    run_label = log_name or f"tier1_s{s}"
    log = RunLog(
        cfg,
        run_label,
        {"seed": s, "epochs": n_epochs, "lr": t1c.lr, "dropout": eff_drop, "weight_decay": eff_wd},
    )
    ckpt_dir = cfg.paths.checkpoints / (log_name or "tier1") / f"seed{s}"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    best, best_path = -1.0, None

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(x_tr))
        total_loss, seen = 0.0, 0
        grad_norms: list[float] = []
        for i in range(0, len(perm), t1c.batch_size):
            idx = perm[i : i + t1c.batch_size]
            xb = x_tr[idx]
            if x_tr_nodns is not None and eff_dns_drop > 0.0:
                use_nd = dns_elig[idx] & (rng.random(len(idx)) < eff_dns_drop)
                if use_nd.any():
                    xb = xb.copy()
                    xb[use_nd] = x_tr_nodns[idx[use_nd]]
            logits = model(torch.from_numpy(xb))
            # Mild binary label smoothing (0.02) prevents logit saturation cliffs that can drop unseen ransomware.
            y_smooth = torch.from_numpy(y_tr[idx]) * 0.98 + 0.01
            loss = loss_fn(logits, y_smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            if math.isfinite(gn):
                grad_norms.append(gn)
            opt.step()
            sched.step()
            total_loss += float(loss.item()) * len(idx)
            seen += len(idx)
        model.eval()
        with torch.inference_mode():
            va_probs = torch.sigmoid(model(torch.from_numpy(x_va))).cpu().numpy()
        auroc = float(roc_auc_score(y_va, va_probs)) if len(np.unique(y_va)) == 2 else 0.5
        log.row(
            epoch,
            {
                "epoch": epoch,
                "step": epoch,
                "train_loss": total_loss / max(seen, 1),
                "val_auroc": auroc,
                "grad_norm_pre_clip_mean": float(np.mean(grad_norms)) if grad_norms else 0.0,
                "grad_norm_pre_clip_max": float(np.max(grad_norms)) if grad_norms else 0.0,
                "seconds": time.time() - t0,
            },
        )
        path = ckpt_dir / f"epoch{epoch:02d}-valauroc-{auroc:.4f}.safetensors"
        model.save(path, {"epoch": epoch, "val_auroc": auroc, "config_hash": config_hash(cfg), "seed": s})
        if auroc > best:
            best, best_path = auroc, path

    assert best_path is not None
    log.finish({"best_val_auroc": best, "checkpoint": best_path.as_posix()})
    if release:
        _release(
            cfg, "tier1", best_path, [best_path, best_path.with_suffix(".json")], {"val_auroc": float(best)}
        )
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
        model = ConnTransformer.from_config(
            cfg.scratch, tr.events[0].shape[1], len(CONTEXT), len(names), cfg.data.max_events
        )
        model.fit_normaliser(tr.events, tr.context, sd_floor=cfg.scratch.sd_floor)
        out = cfg.paths.checkpoints / "ssl" / f"conn_mem_seed{s}.safetensors"
        pretrain_conn_mem(
            cfg,
            model,
            tr.events,
            tr.context,
            wids,
            y=None,
            epochs=epochs or cfg.scratch.ssl_epochs,
            mask_prob=cfg.scratch.ssl_mask_prob,
            seed=s,
            out_path=out,
        )
        return out
    if model_kind == "image":
        rasters, _, _ = _load_images_for_ws(cfg, tr)
        model_img = TrafficImageCNN(
            n_classes=len(names), d_model=cfg.traffic_image.d_embed, dropout=cfg.traffic_image.dropout
        )
        out = cfg.paths.checkpoints / "ssl" / f"image_patch_seed{s}.safetensors"
        pretrain_image_masked_patch(
            cfg,
            model_img,
            rasters,
            wids,
            y=None,
            epochs=epochs or 8,
            seed=s,
            out_path=out,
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
    has_dns_drop_prob_override: float | None = None,
    use_swa: bool | None = None,
    min_epochs_override: int | None = None,
    optimizer_name: str = "adamw",
    loss_mode: str = "la_ce",
    log_name: str = "conn",
    release: bool = True,
    train_ws: WindowSet | None = None,
    val_ws: WindowSet | None = None,
) -> Path:
    """Train ConnTransformer (window-weighted continuous normalizer, DNS dropout, LA-CE + SupCon, OneCycleLR)."""
    sc = cfg.scratch
    s = cfg.seed if seed is None else int(seed)
    make_repeatable(s, cfg.threads)
    names = classes(cfg)
    tr = train_ws if train_ws is not None else load_windows(cfg, ("train",), purpose="train")
    Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger).require("windows", tr.meta["window_id"].to_list())
    va = val_ws if val_ws is not None else load_windows(cfg, ("val",), purpose="early-stopping")
    if (tr.y == UNKNOWN).any():
        raise ValueError("train split contains windows outside the known classes")

    model = ConnTransformer.from_config(
        sc, tr.events[0].shape[1], len(CONTEXT), len(names), cfg.data.max_events
    )
    if ssl_init is not None and ssl_init.exists():
        model.load_state_dict(load_file(str(ssl_init)), strict=True)
        logger.bind(ssl_init=ssl_init.as_posix()).info("loaded SSL MEM weights into ConnTransformer")
    model.fit_normaliser(tr.events, tr.context, sd_floor=sc.sd_floor)

    counts = np.bincount(tr.y, minlength=len(names)).astype(np.float64)
    log_prior_np, present_cls = _class_log_priors(counts)
    log_prior_t = torch.tensor(log_prior_np, dtype=torch.float32)

    eff_tau_la = (
        0.0 if loss_mode in ("inv_freq_ce", "focal") else (sc.tau_la if tau_la is None else float(tau_la))
    )
    eff_supcon = sc.supcon_weight if supcon_weight is None else float(supcon_weight)
    # Gentler fine-tune LR after MEM SSL (1.5e-4 vs 3e-4 from scratch) prevents destabilizing SSL representations.
    has_ssl = ssl_init is not None and ssl_init.exists()
    eff_lr = (sc.lr * 0.5 if has_ssl else sc.lr) if lr_override is None else float(lr_override)
    eff_ls = float(getattr(sc, "label_smoothing", 0.0))
    eff_drop = sc.event_dropout if event_dropout_override is None else float(event_dropout_override)
    eff_dns_drop = (
        float(getattr(cfg.data, "has_dns_drop_prob", 0.0))
        if has_dns_drop_prob_override is None
        else float(has_dns_drop_prob_override)
    )
    eff_swa = bool(getattr(sc, "use_swa", False)) if use_swa is None else bool(use_swa)

    # Enforce w_k = 1 whenever tau_la > 0 (Spec §5.2, I6).
    if eff_tau_la > 0.0:
        weights_np = np.ones(len(names), dtype=np.float64)
        weights_t = None
    elif loss_mode == "inv_freq_ce" or (loss_mode == "la_ce" and sc.class_balance):
        weights_np = counts.sum() / (len(names) * np.maximum(counts, 1.0))
        weights_t = torch.tensor(weights_np, dtype=torch.float32)
    else:
        weights_np = np.ones(len(names), dtype=np.float64)
        weights_t = None

    if optimizer_name == "sgd":
        opt: torch.optim.Optimizer = torch.optim.SGD(
            model.parameters(),
            lr=eff_lr,
            momentum=0.9,
            weight_decay=sc.weight_decay,
        )
    else:
        opt = torch.optim.AdamW(_adamw_param_groups(model, sc.weight_decay), lr=eff_lr)

    n_epochs = epochs or sc.epochs
    steps_per_epoch = max(1, math.ceil(len(tr) / sc.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=eff_lr,
        total_steps=n_epochs * steps_per_epoch,
        pct_start=sc.warmup_frac,
        anneal_strategy="cos",
        final_div_factor=max(eff_lr / 1e-5, 1.0),
    )
    rng = np.random.default_rng(s)
    lengths = np.array([len(e) for e in tr.events])
    log = RunLog(
        cfg,
        log_name,
        {
            "seed": s,
            "epochs": n_epochs,
            "tau_la": eff_tau_la,
            "supcon_weight": eff_supcon,
            "lr": eff_lr,
            "weight_decay": sc.weight_decay,
            "dropout": sc.dropout,
            "label_smoothing": eff_ls,
            "ssl_init": ssl_init.as_posix() if has_ssl and ssl_init is not None else None,
            "event_dropout": eff_drop,
            "has_dns_drop_prob": eff_dns_drop,
            "use_swa": eff_swa,
            "optimizer": optimizer_name,
            "loss_mode": loss_mode,
        },
    )
    ckpt_dir = cfg.paths.checkpoints / log_name / f"seed{s}"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    known = va.y != UNKNOWN
    swa = SWAWeightAverager(model) if eff_swa else None
    swa_start = max(1, int(math.ceil(n_epochs * sc.swa_start_frac)))
    min_ep = min(min_epochs_override if min_epochs_override is not None else sc.min_epochs, n_epochs)

    best_sel, best_f1, best_path, stale = -1.0, -1.0, None, 0
    logger.bind(
        train=len(tr),
        val=len(va),
        classes=names,
        class_counts=counts.tolist(),
        tau_la=eff_tau_la,
        has_dns_drop_prob=eff_dns_drop,
        use_swa=eff_swa,
        seed=s,
    ).info("conn training start")

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        total, n_seen = 0.0, 0
        grad_norms: list[float] = []
        for idx in _batches(lengths, sc.batch_size, rng):
            aug_pairs = [
                _augment_window(
                    tr.events[i],
                    tr.context[i],
                    rng,
                    sc.crop_min,
                    eff_drop,
                    cfg.data.window_seconds,
                    has_dns_drop_prob=eff_dns_drop,
                )
                for i in idx
            ]
            ev_b = [p[0] for p in aug_pairs]
            ctx_b = np.stack([p[1] for p in aug_pairs], axis=0)
            x, pad, ctx = collate(ev_b, ctx_b, cfg.data.max_events)
            y_b = torch.from_numpy(tr.y[idx])
            logits_b, _, p_sup = model.forward_with_embed(x, pad, ctx)
            loss = (
                focal_loss(logits_b, y_b, gamma=2.0)
                if loss_mode == "focal"
                else logit_adjusted_ce(
                    logits_b, y_b, log_prior_t, eff_tau_la, weights_t, label_smoothing=eff_ls
                )
            )
            if eff_supcon > 0.0:
                loss = loss + eff_supcon * supcon_loss(p_sup, y_b, sc.supcon_temp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), sc.grad_clip).item())
            if math.isfinite(gn):
                grad_norms.append(gn)
            opt.step()
            sched.step()
            total += float(loss.item()) * len(idx)
            n_seen += len(idx)

        if swa is not None and epoch >= swa_start:
            swa.update(model)

        logits = predict_conn(model, va)
        lk = torch.from_numpy(logits[known])
        val_loss = (
            float(
                logit_adjusted_ce(
                    lk, torch.from_numpy(va.y[known]), log_prior_t, eff_tau_la, weights_t
                ).item()
            )
            if known.any()
            else 0.0
        )
        s_sel, f1, ood, ece_adj = _composite_selection_score(
            logits,
            va.y,
            len(names),
            log_prior_np,
            eff_tau_la,
            weights_np if eff_tau_la == 0.0 else None,
            cfg.evaluation.ece_bins,
            present_classes=present_cls,
        )
        z_adj_eval = logits.astype(np.float64).copy()
        if eff_tau_la > 0.0:
            z_adj_eval = z_adj_eval + eff_tau_la * log_prior_np[None, :]
        elif weights_t is not None:
            z_adj_eval = z_adj_eval - np.log(np.maximum(weights_np, 1e-12))[None, :]
        pred = z_adj_eval.argmax(1)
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
            "grad_norm_pre_clip_mean": float(np.mean(grad_norms)) if grad_norms else 0.0,
            "grad_norm_pre_clip_max": float(np.max(grad_norms)) if grad_norms else 0.0,
            "lr": float(sched.get_last_lr()[0]),
            "seconds": time.time() - t0,
        }
        log.row(epoch, row)
        path = ckpt_dir / f"epoch{epoch:02d}-valf1-{f1:.4f}.safetensors"
        model.save(
            path,
            {
                "classes": names,
                "features": event_feature_names(),
                "context": list(CONTEXT),
                "epoch": epoch,
                "val_macro_f1": float(f1),
                "config_hash": config_hash(cfg),
                "seed": s,
                "tau_la": eff_tau_la,
                "log_prior": log_prior_np.tolist(),
                "class_weights": weights_np.tolist(),
                "val_selection_score": float(s_sel),
            },
        )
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
            logits_swa,
            va.y,
            len(names),
            log_prior_np,
            eff_tau_la,
            weights_np if eff_tau_la == 0.0 else None,
            cfg.evaluation.ece_bins,
            present_classes=present_cls,
        )
        swa_path = ckpt_dir / f"epoch{n_epochs:02d}-swa-valf1-{f1_swa:.4f}.safetensors"
        model.save(
            swa_path,
            {
                "classes": names,
                "features": event_feature_names(),
                "context": list(CONTEXT),
                "epoch": n_epochs,
                "val_macro_f1": float(f1_swa),
                "config_hash": config_hash(cfg),
                "seed": s,
                "tau_la": eff_tau_la,
                "log_prior": log_prior_np.tolist(),
                "class_weights": weights_np.tolist(),
                "val_selection_score": float(s_swa),
            },
        )
        if s_swa >= best_sel:
            best_sel, best_f1, best_path = s_swa, f1_swa, swa_path
            logger.bind(
                swa_sel=round(s_swa, 4),
                swa_f1=round(f1_swa, 4),
                swa_ood=round(ood_swa, 4),
                swa_ece=round(ece_swa, 4),
            ).info("SWA checkpoint selected")

    assert best_path is not None
    log.finish(
        {
            "best_val_selection_score": best_sel,
            "best_val_macro_f1": best_f1,
            "checkpoint": best_path.as_posix(),
        }
    )
    if release:
        _release(
            cfg,
            "conn",
            best_path,
            [best_path, best_path.with_suffix(".json")],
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
    lr_override: float | None = None,
    has_dns_drop_prob_override: float | None = None,
    use_swa: bool | None = None,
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
    has_ssl = ssl_init is not None and ssl_init.exists()
    if has_ssl and ssl_init is not None:
        model.load_state_dict(load_file(str(ssl_init)), strict=True)

    counts = np.bincount(tr.y, minlength=len(names)).astype(np.float64)
    log_prior_np, present_cls = _class_log_priors(counts)
    log_prior_t = torch.tensor(log_prior_np, dtype=torch.float32)
    eff_tau_la = ic.tau_la if tau_la is None else float(tau_la)
    eff_supcon = ic.supcon_weight if supcon_weight is None else float(supcon_weight)
    eff_swa = bool(getattr(ic, "use_swa", False)) if use_swa is None else bool(use_swa)
    eff_lr = (ic.lr * 0.5 if has_ssl else ic.lr) if lr_override is None else float(lr_override)
    eff_ls = float(getattr(ic, "label_smoothing", 0.0))
    eff_dns_drop = (
        float(getattr(cfg.data, "has_dns_drop_prob", 0.0))
        if has_dns_drop_prob_override is None
        else float(has_dns_drop_prob_override)
    )
    dns_eligible = has_min_non_dns_events(tr.events) if eff_dns_drop > 0.0 else np.zeros(len(tr), dtype=bool)

    opt = torch.optim.AdamW(_adamw_param_groups(model, ic.weight_decay), lr=eff_lr)
    n_epochs = epochs or ic.epochs
    steps_per_epoch = max(1, math.ceil(len(tr) / ic.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=eff_lr,
        total_steps=n_epochs * steps_per_epoch,
        pct_start=0.15,
        anneal_strategy="cos",
        final_div_factor=max(eff_lr / 1e-5, 1.0),
    )
    rng = np.random.default_rng(s)
    log = RunLog(
        cfg,
        log_name,
        {
            "seed": s,
            "epochs": n_epochs,
            "lr": eff_lr,
            "weight_decay": ic.weight_decay,
            "dropout": ic.dropout,
            "label_smoothing": eff_ls,
            "has_dns_drop_prob": eff_dns_drop,
            "tau_la": eff_tau_la,
            "supcon_weight": eff_supcon,
            "use_swa": eff_swa,
        },
    )
    ckpt_dir = cfg.paths.checkpoints / log_name / f"seed{s}"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    swa = SWAWeightAverager(model) if eff_swa else None
    swa_start = max(1, int(math.ceil(n_epochs * ic.swa_start_frac)))
    known = va.y != UNKNOWN
    best_sel, best_f1, best_path = -1.0, -1.0, None

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        perm = rng.permutation(len(tr))
        total, n_seen = 0.0, 0
        grad_norms: list[float] = []
        for i in range(0, len(perm), ic.batch_size):
            idx = perm[i : i + ic.batch_size]
            rb_np = r_tr[idx]
            if eff_dns_drop > 0.0 and dns_eligible[idx].any():
                rb_np, _ = augment_raster_dns_drop(
                    rb_np,
                    rng=rng,
                    has_dns_drop_prob=eff_dns_drop,
                    eligible_mask=dns_eligible[idx],
                )
            rb = torch.from_numpy(rb_np)
            sb = torch.from_numpy(s_tr[idx])
            yb = torch.from_numpy(tr.y[idx])
            lg, _, p_sup = model.forward_with_embed(rb, sb)
            loss = logit_adjusted_ce(lg, yb, log_prior_t, eff_tau_la, None, label_smoothing=eff_ls)
            if eff_supcon > 0.0:
                loss = loss + eff_supcon * supcon_loss(p_sup, yb, ic.supcon_temp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), ic.grad_clip).item())
            if math.isfinite(gn):
                grad_norms.append(gn)
            opt.step()
            sched.step()
            total += float(loss.item()) * len(idx)
            n_seen += len(idx)

        if swa is not None and epoch >= swa_start:
            swa.update(model)

        logits = predict_image(model, r_va, s_va)
        val_loss = (
            float(
                logit_adjusted_ce(
                    torch.from_numpy(logits[known]),
                    torch.from_numpy(va.y[known]),
                    log_prior_t,
                    eff_tau_la,
                    None,
                ).item()
            )
            if known.any()
            else 0.0
        )
        s_sel, f1, ood, ece_adj = _composite_selection_score(
            logits,
            va.y,
            len(names),
            log_prior_np,
            eff_tau_la,
            None,
            cfg.evaluation.ece_bins,
            present_classes=present_cls,
        )
        log.row(
            epoch,
            {
                "epoch": epoch,
                "step": epoch * steps_per_epoch,
                "train_loss": total / max(n_seen, 1),
                "val_loss": val_loss,
                "val_macro_f1": f1,
                "val_unknown_auroc_msp": ood,
                "val_ece_adj": ece_adj,
                "val_selection_score": s_sel,
                "grad_norm_pre_clip_mean": float(np.mean(grad_norms)) if grad_norms else 0.0,
                "grad_norm_pre_clip_max": float(np.max(grad_norms)) if grad_norms else 0.0,
                "seconds": time.time() - t0,
            },
        )
        path = ckpt_dir / f"epoch{epoch:02d}-valf1-{f1:.4f}.safetensors"
        model.save(
            path,
            {
                "classes": names,
                "epoch": epoch,
                "val_macro_f1": float(f1),
                "config_hash": config_hash(cfg),
                "seed": s,
                "tau_la": eff_tau_la,
                "log_prior": log_prior_np.tolist(),
                "class_weights": [1.0] * len(names),
                "val_selection_score": float(s_sel),
            },
        )
        if s_sel > best_sel:
            best_sel, best_f1, best_path = s_sel, f1, path

    if swa is not None and swa.count >= 2:
        swa.apply_to(model)
        _refresh_bn_stats(model, r_tr, s_tr, batch_size=ic.batch_size)
        logits_swa = predict_image(model, r_va, s_va)
        s_swa, f1_swa, _, _ = _composite_selection_score(
            logits_swa,
            va.y,
            len(names),
            log_prior_np,
            eff_tau_la,
            None,
            cfg.evaluation.ece_bins,
            present_classes=present_cls,
        )
        swa_path = ckpt_dir / f"epoch{n_epochs:02d}-swa-valf1-{f1_swa:.4f}.safetensors"
        model.save(
            swa_path,
            {
                "classes": names,
                "epoch": n_epochs,
                "val_macro_f1": float(f1_swa),
                "config_hash": config_hash(cfg),
                "seed": s,
                "tau_la": eff_tau_la,
                "log_prior": log_prior_np.tolist(),
                "class_weights": [1.0] * len(names),
                "val_selection_score": float(s_swa),
            },
        )
        if s_swa >= best_sel:
            best_sel, best_f1, best_path = s_swa, f1_swa, swa_path

    assert best_path is not None
    log.finish(
        {
            "best_val_selection_score": best_sel,
            "best_val_macro_f1": best_f1,
            "checkpoint": best_path.as_posix(),
        }
    )
    if release:
        _release(
            cfg,
            "image",
            best_path,
            [best_path, best_path.with_suffix(".json")],
            {"val_macro_f1": float(best_f1), "val_selection_score": float(best_sel)},
        )
        return cfg.paths.checkpoints / "release" / "image" / best_path.name
    return best_path


# ---------------------------------------------------------------- Modality-2 string trainers (MiniLM prod + ModernBERT LoRA)


def train_text(
    cfg: Config,
    epochs: int | None = None,
    seed: int | None = None,
    *,
    backbone: str | None = None,
    unfreeze_layers: int | None = None,
    lora_r: int | None = None,
    lr_override: float | None = None,
    max_hard_negs: int | None = None,
    log_name: str = "text",
    release: bool = True,
) -> Path:
    """Fine-tune Modality-2 string encoder strictly on the registered ``strings`` + ``hard_neg_strings`` corpus.

    Dispatches to production ``MiniLMTextClassifier`` (22.71M, 384-d) when ``cfg.text.production_backbone == 'minilm'``
    and ``lora_r`` is not requested; otherwise runs ModernBERT-base + LoRA (151.28M, 768-d) for A8/E1 ablations.
    """
    eff_backbone = backbone or (
        "modernbert"
        if lora_r is not None
        else getattr(getattr(cfg, "text", None), "production_backbone", "modernbert")
    )
    if eff_backbone == "minilm":
        return train_minilm_text(
            cfg,
            epochs=epochs,
            seed=seed,
            lr=lr_override,
            unfreeze_layers=unfreeze_layers,
            max_hard_negs=max_hard_negs,
            log_name=log_name,
            release=release,
        )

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
        opt,
        max_lr=eff_lr,
        total_steps=n_epochs * steps_per_epoch,
        pct_start=ft.warmup_frac,
    )
    eval_every = max(1, steps_per_epoch // ft.evals_per_epoch)
    rng = np.random.default_rng(s)
    texts, labels = tr["text"].to_list(), tr["label"].to_numpy()
    log = RunLog(
        cfg,
        log_name,
        {
            "seed": s,
            "backbone": "modernbert",
            "lora_r": lora_r or ft.lora_r,
            "lr": eff_lr,
            "train_items": tr.height,
            "max_hard_negs": max_hard_negs,
        },
    )
    ckpt_dir = cfg.paths.checkpoints / log_name / f"seed{s}"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    best, best_dir, stale, step = -1.0, None, 0, 0
    running, seen, t0 = 0.0, 0, time.time()
    grad_norms: list[float] = []
    logger.bind(train=tr.height, val=va.height, trainable=sum(p.numel() for p in params), seed=s).info(
        "modernbert text training start"
    )

    for epoch in range(1, n_epochs + 1):
        perm = rng.permutation(tr.height)
        for b in range(steps_per_epoch):
            idx = perm[b * ft.batch_size : (b + 1) * ft.batch_size]
            model.train()
            enc = tok(
                [texts[i] for i in idx],
                truncation=True,
                max_length=ft.max_length,
                padding=True,
                return_tensors="pt",
            )
            loss = F.cross_entropy(model(**enc).logits, torch.from_numpy(labels[idx]).long())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, ft.grad_clip).item())
            if math.isfinite(gn):
                grad_norms.append(gn)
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
            val_loss = float(
                -np.mean(y * np.log(np.clip(p, 1e-7, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-7, 1)))
            )
            row = {
                "epoch": round(step / steps_per_epoch, 3),
                "step": step,
                "train_loss": running / max(seen, 1),
                "val_loss": val_loss,
                "val_auroc": auroc,
                "val_f1": float(f1_score(y, p >= 0.5)),
                "grad_norm_pre_clip_mean": float(np.mean(grad_norms)) if grad_norms else 0.0,
                "grad_norm_pre_clip_max": float(np.max(grad_norms)) if grad_norms else 0.0,
                "lr": float(sched.get_last_lr()[0]),
                "seconds": time.time() - t0,
            }
            log.row(step, row)
            running, seen, t0 = 0.0, 0, time.time()
            grad_norms.clear()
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
            cfg,
            "text",
            best_dir,
            sorted(f for f in best_dir.iterdir() if f.suffix in (".json", ".safetensors")),
            {"val_auroc": round(best, 6)},
        )
        return cfg.paths.checkpoints / "release" / "text"
    return best_dir


# ---------------------------------------------------------------- Stage-2 DecoupledFusion + Stage-1/Dual-Mode kNN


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
    """Train Stage-2 DecoupledFusionModule on FROZEN Stage-1 embeddings and fit Stage-1 [z_conn||z_img] Deep kNN."""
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

    pres_tr = np.stack(
        [np.ones(len(tr), dtype=bool), ht_tr.astype(bool), np.ones(len(tr), dtype=bool)], axis=1
    )
    pres_va = np.stack(
        [np.ones(len(va), dtype=bool), ht_va.astype(bool), np.ones(len(va), dtype=bool)], axis=1
    )

    eff_fus_drop = max(float(fc.dropout), 0.20)
    eff_fus_wd = max(float(fc.weight_decay), 0.05)
    eff_fus_ls = float(getattr(cfg.scratch, "label_smoothing", 0.03))
    fusion = DecoupledFusionModule(
        d_conn=zc_tr.shape[1],
        d_text_raw=zt_tr.shape[1],
        d_img=zi_tr.shape[1],
        d_model=fc.d_model,
        n_layers=fc.n_layers,
        n_heads=fc.n_heads,
        ffn=fc.ffn,
        n_classes=len(names),
        dropout=eff_fus_drop,
        p_drop_text=fc.p_drop_text,
        p_drop_img=fc.p_drop_img,
    )
    counts = np.bincount(tr.y, minlength=len(names)).astype(np.float64)
    log_prior_np, present_cls = _class_log_priors(counts)
    log_prior_t = torch.tensor(log_prior_np, dtype=torch.float32)

    opt = torch.optim.AdamW(_adamw_param_groups(fusion, eff_fus_wd), lr=fc.lr)
    n_epochs = epochs or fc.epochs
    steps_per_epoch = max(1, math.ceil(len(tr) / fc.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=fc.lr,
        total_steps=n_epochs * steps_per_epoch,
        pct_start=0.15,
        anneal_strategy="cos",
        final_div_factor=max(fc.lr / 1e-5, 1.0),
    )
    rng = np.random.default_rng(s)
    ood_cfg = getattr(cfg, "ood", None)
    ood_space = ood_cfg.space if ood_cfg is not None else "stage1_concat"
    knn_k = int(ood_cfg.k if ood_cfg is not None else fc.knn_k)
    knn_metric = ood_cfg.metric if ood_cfg is not None else fc.knn_metric
    log = RunLog(
        cfg,
        log_name,
        {
            "seed": s,
            "epochs": n_epochs,
            "tau_la": fc.tau_la,
            "p_drop_text": fc.p_drop_text,
            "p_drop_img": fc.p_drop_img,
            "text_dim": int(zt_tr.shape[1]),
            "ood_space": ood_space,
            "dropout": eff_fus_drop,
            "weight_decay": eff_fus_wd,
            "label_smoothing": eff_fus_ls,
        },
    )
    ckpt_dir = cfg.paths.checkpoints / log_name / f"seed{s}"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    best_sel, best_f1, best_path = -1.0, -1.0, None
    known_va = va.y != UNKNOWN

    zc_va_t, zt_va_t, zi_va_t, p_va_t = (
        torch.from_numpy(zc_va),
        torch.from_numpy(zt_va),
        torch.from_numpy(zi_va),
        torch.from_numpy(pres_va),
    )

    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        fusion.train()
        perm = rng.permutation(len(tr))
        total, n_seen = 0.0, 0
        grad_norms: list[float] = []
        for i in range(0, len(perm), fc.batch_size):
            idx = perm[i : i + fc.batch_size]
            lg, _ = fusion(
                torch.from_numpy(zc_tr[idx]),
                torch.from_numpy(zt_tr[idx]),
                torch.from_numpy(zi_tr[idx]),
                torch.from_numpy(pres_tr[idx]),
            )
            loss = logit_adjusted_ce(
                lg, torch.from_numpy(tr.y[idx]), log_prior_t, fc.tau_la, None, label_smoothing=eff_fus_ls
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(fusion.parameters(), 1.0).item())
            if math.isfinite(gn):
                grad_norms.append(gn)
            opt.step()
            sched.step()
            total += float(loss.item()) * len(idx)
            n_seen += len(idx)
        fusion.eval()
        with torch.inference_mode():
            va_lg, _ = fusion(zc_va_t, zt_va_t, zi_va_t, p_va_t)
            va_lg_np = va_lg.cpu().numpy()
        val_loss = (
            float(
                logit_adjusted_ce(
                    torch.from_numpy(va_lg_np[known_va]),
                    torch.from_numpy(va.y[known_va]),
                    log_prior_t,
                    fc.tau_la,
                    None,
                ).item()
            )
            if known_va.any()
            else 0.0
        )
        s_sel, f1, ood, ece_adj = _composite_selection_score(
            va_lg_np,
            va.y,
            len(names),
            log_prior_np,
            fc.tau_la,
            None,
            cfg.evaluation.ece_bins,
            present_classes=present_cls,
        )
        log.row(
            epoch,
            {
                "epoch": epoch,
                "step": epoch,
                "train_loss": total / max(n_seen, 1),
                "val_loss": val_loss,
                "val_macro_f1": f1,
                "val_unknown_auroc_msp": ood,
                "val_ece_adj": ece_adj,
                "val_selection_score": s_sel,
                "grad_norm_pre_clip_mean": float(np.mean(grad_norms)) if grad_norms else 0.0,
                "grad_norm_pre_clip_max": float(np.max(grad_norms)) if grad_norms else 0.0,
                "seconds": time.time() - t0,
            },
        )
        path = ckpt_dir / f"epoch{epoch:02d}-valf1-{f1:.4f}.safetensors"
        fusion.save(
            path,
            {
                "classes": names,
                "epoch": epoch,
                "val_macro_f1": float(f1),
                "config_hash": config_hash(cfg),
                "seed": s,
                "tau_la": fc.tau_la,
                "log_prior": log_prior_np.tolist(),
                "class_weights": [1.0] * len(names),
                "val_selection_score": float(s_sel),
            },
        )
        if s_sel > best_sel:
            best_sel, best_f1, best_path = s_sel, f1, path

    assert best_path is not None
    # Reload best fusion checkpoint and build Deep kNN bank (Stage-1 [z_conn || z_img] + DNS-dropped bank for P1/DoH!).
    best_fusion, _ = DecoupledFusionModule.load(best_path)
    if ood_space == "stage1_concat":
        ref_bank = stage1_concat_embeddings(zc_tr, zi_tr)
        ref_nodns: np.ndarray | None = None
        eff_dns_drop = float(getattr(cfg.data, "has_dns_drop_prob", 0.0))
        dns_elig = has_min_non_dns_events(tr.events) if eff_dns_drop > 0.0 else np.zeros(len(tr), dtype=bool)
        if dns_elig.any():
            idx_dns = np.flatnonzero(dns_elig)
            rng_dns = np.random.default_rng(s + 909)
            aug_pairs = [
                augment_with_context(
                    tr.events[int(i)],
                    tr.context[int(i)],
                    rng_dns,
                    1.0,
                    0.0,
                    has_dns_drop_prob=1.0,
                    window_seconds=float(cfg.data.window_seconds),
                    log_dt_idx=LOG_DT_IDX,
                    rel_t_idx=REL_T_IDX,
                )
                for i in idx_dns
            ]
            ws_nodns = WindowSet(
                meta=tr.meta[idx_dns.tolist()],
                events=[p[0] for p in aug_pairs],
                context=np.stack([p[1] for p in aug_pairs], axis=0),
                y=tr.y[idx_dns],
            )
            zc_nodns = predict_conn(conn_model, ws_nodns, embed=True)
            r_nodns, _ = augment_raster_dns_drop(
                r_tr[idx_dns], dns_drop_mask=np.ones(len(idx_dns), dtype=bool)
            )
            zi_nodns = predict_image(image_model, r_nodns, s_tr[idx_dns], embed=True)
            ref_nodns = stage1_concat_embeddings(zc_nodns, zi_nodns)
        knn = DeepKNN(k=knn_k, metric=knn_metric, space="stage1_concat").fit(ref_bank, ref_nodns)
    else:
        with torch.inference_mode():
            _, zf_native = best_fusion(
                torch.from_numpy(zc_tr),
                torch.from_numpy(zt_tr),
                torch.from_numpy(zi_tr),
                torch.from_numpy(pres_tr),
            )
            zf_native_np = zf_native.cpu().numpy()
            zf_drop_np = None
            if fc.dual_mode_knn and ht_tr.any():
                idx_t = np.flatnonzero(ht_tr)
                pres_drop = np.stack(
                    [
                        np.ones(len(idx_t), dtype=bool),
                        np.zeros(len(idx_t), dtype=bool),
                        np.ones(len(idx_t), dtype=bool),
                    ],
                    axis=1,
                )
                _, zf_drop = best_fusion(
                    torch.from_numpy(zc_tr[idx_t]),
                    torch.zeros((len(idx_t), zt_tr.shape[1]), dtype=torch.float32),
                    torch.from_numpy(zi_tr[idx_t]),
                    torch.from_numpy(pres_drop),
                )
                zf_drop_np = zf_drop.cpu().numpy()
        knn = DeepKNN(k=knn_k, metric=knn_metric, space="fused").fit(zf_native_np, zf_drop_np)
    knn_path = ckpt_dir / "ood_knn_bank.npz"
    knn.save(knn_path)
    log.finish(
        {
            "best_val_selection_score": best_sel,
            "best_val_macro_f1": best_f1,
            "ood_space": ood_space,
            "knn_native": knn.n_native,
            "knn_text_dropped": knn.n_text_dropped,
        }
    )
    if release:
        _release(
            cfg,
            "fusion",
            best_path,
            [best_path, best_path.with_suffix(".json"), knn_path, knn_path.with_suffix(".json")],
            {"val_macro_f1": float(best_f1), "val_selection_score": float(best_sel)},
        )
        return cfg.paths.checkpoints / "release" / "fusion" / best_path.name
    return best_path


# ---------------------------------------------------------------- Production MiniLM text trainer (v1.1.0 T2-4)


def train_minilm_text(
    cfg: Config,
    epochs: int | None = None,
    seed: int | None = None,
    lr: float | None = None,
    max_length: int | None = None,
    out_path: Path | None = None,
    *,
    unfreeze_layers: int | None = None,
    max_hard_negs: int | None = None,
    log_name: str | None = None,
    release: bool = False,
) -> Path:
    """Fine-tune compact 22.71M ``all-MiniLM-L6-v2`` (last-2-layers + head) on the registered ``strings`` ledger."""
    from trilens.models.text import MiniLMTextClassifier, load_tokenizer, score_strings

    tc = getattr(cfg, "text", None)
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

    minilm_dir = tc.model_dir if tc is not None else cfg.retrieval.model_dir
    eff_unfreeze = (
        int(tc.unfreeze_layers if tc is not None else 2) if unfreeze_layers is None else int(unfreeze_layers)
    )
    eff_lr = float(tc.lr if tc is not None else 5e-4) if lr is None else float(lr)
    eff_wd = float(tc.weight_decay if tc is not None else 0.01)
    eff_warmup = float(tc.warmup_frac if tc is not None else 0.1)
    eff_clip = float(tc.grad_clip if tc is not None else 1.0)
    eff_max_len = int(tc.max_length if tc is not None else 64) if max_length is None else int(max_length)
    n_epochs = int(tc.epochs if tc is not None else 6) if epochs is None else int(epochs)
    bs = int(tc.batch_size if tc is not None else cfg.finetune.batch_size)
    patience = int(tc.patience if tc is not None else 2)
    evals_per_ep = int(tc.evals_per_epoch if tc is not None else 3)

    tok = load_tokenizer(minilm_dir)
    model = MiniLMTextClassifier(minilm_dir, unfreeze_layers=eff_unfreeze)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=eff_lr, weight_decay=eff_wd)
    steps_per_epoch = max(1, math.ceil(tr.height / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=eff_lr,
        total_steps=n_epochs * steps_per_epoch,
        pct_start=eff_warmup,
    )
    eval_every = max(1, steps_per_epoch // evals_per_ep)
    rng = np.random.default_rng(s)
    texts, labels = tr["text"].to_list(), tr["label"].to_numpy()
    va_texts, va_y = va["text"].to_list(), va["label"].to_numpy()

    run_label = log_name or f"minilm_text_s{s}"
    log = RunLog(
        cfg,
        run_label,
        {
            "seed": s,
            "backbone": "minilm",
            "epochs": n_epochs,
            "lr": eff_lr,
            "max_length": eff_max_len,
            "unfreeze_layers": eff_unfreeze,
            "train_items": tr.height,
            "max_hard_negs": max_hard_negs,
        },
    )
    ckpt_dir = cfg.paths.checkpoints / run_label / f"seed{s}"
    if out_path is None:
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    best, best_f1, best_path, stale, step = -1.0, 0.0, None, 0, 0
    running, seen, t0 = 0.0, 0, time.time()
    grad_norms: list[float] = []
    logger.bind(
        train=tr.height,
        val=va.height,
        trainable=sum(p.numel() for p in params),
        unfreeze_layers=eff_unfreeze,
        lr=eff_lr,
        seed=s,
    ).info("minilm text training start")

    for epoch in range(1, n_epochs + 1):
        perm = rng.permutation(tr.height)
        for b in range(steps_per_epoch):
            idx = perm[b * bs : (b + 1) * bs]
            model.train()
            enc = tok(
                [texts[j] for j in idx],
                truncation=True,
                max_length=eff_max_len,
                padding=True,
                return_tensors="pt",
            )
            logits, _ = model(enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids"))
            loss = F.cross_entropy(logits, torch.from_numpy(labels[idx]).long())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, eff_clip).item())
            if math.isfinite(gn):
                grad_norms.append(gn)
            opt.step()
            sched.step()
            step += 1
            running += float(loss.item()) * len(idx)
            seen += len(idx)
            if step % eval_every and b != steps_per_epoch - 1:
                continue
            model.eval()
            p = np.array(score_strings(model, tok, va_texts, eff_max_len))
            auroc = float(roc_auc_score(va_y, p))
            f1_v = float(f1_score(va_y, p >= 0.5))
            val_loss = float(
                -np.mean(va_y * np.log(np.clip(p, 1e-7, 1)) + (1 - va_y) * np.log(np.clip(1 - p, 1e-7, 1)))
            )
            ep_frac = round(step / steps_per_epoch, 3)
            log.row(
                step,
                {
                    "epoch": ep_frac,
                    "step": step,
                    "train_loss": running / max(seen, 1),
                    "val_loss": val_loss,
                    "val_auroc": auroc,
                    "val_f1": f1_v,
                    "grad_norm_pre_clip_mean": float(np.mean(grad_norms)) if grad_norms else 0.0,
                    "grad_norm_pre_clip_max": float(np.max(grad_norms)) if grad_norms else 0.0,
                    "lr": float(sched.get_last_lr()[0]),
                    "seconds": time.time() - t0,
                },
            )
            running, seen, t0 = 0.0, 0, time.time()
            grad_norms.clear()
            side_extra = {
                "max_length": eff_max_len,
                "epoch": ep_frac,
                "val_auroc": auroc,
                "val_f1": f1_v,
                "seed": s,
                "config_hash": config_hash(cfg),
            }
            if out_path is not None:
                if auroc > best:
                    best, best_f1, best_path, stale = auroc, f1_v, out_path, 0
                    model.save(out_path, side_extra)
                else:
                    stale += 1
            else:
                out_f = ckpt_dir / f"epoch{epoch:02d}-step{step:04d}-valauroc-{auroc:.4f}.safetensors"
                model.save(out_f, side_extra)
                if auroc > best:
                    best, best_f1, best_path, stale = auroc, f1_v, out_f, 0
                else:
                    stale += 1
        if stale >= patience * evals_per_ep:
            logger.bind(epoch=epoch, best=round(best, 4)).info("early stopping")
            break

    assert best_path is not None
    log.finish({"best_val_auroc": best, "best_val_f1": best_f1, "checkpoint": best_path.as_posix()})
    if release:
        rel_files = [best_path]
        if best_path.with_suffix(".json").is_file():
            rel_files.append(best_path.with_suffix(".json"))
        _release(cfg, "text", best_path, rel_files, {"val_auroc": round(best, 6)})
        return cfg.paths.checkpoints / "release" / "text" / best_path.name
    return best_path


# ---------------------------------------------------------------- multi-seed & OFAT sweep orchestration


def _load_text_checkpoint(
    cfg: Config,
    text_ckpt_or_dir: Path,
) -> tuple[torch.nn.Module, object, int, int]:
    """Load either a MiniLM ``.safetensors`` checkpoint or a ModernBERT+LoRA adapter dir -> ``(model, tok, dim, max_len)``."""
    from trilens.models.text import (
        MODERNBERT_EMBED_DIM,
        MiniLMTextClassifier,
        load_lora,
        load_tokenizer,
    )

    if text_ckpt_or_dir.is_file() and text_ckpt_or_dir.suffix == ".safetensors":
        minilm_dir = cfg.text.model_dir if hasattr(cfg, "text") else cfg.retrieval.model_dir
        tok = load_tokenizer(minilm_dir)
        model, _ = MiniLMTextClassifier.load_with_meta(minilm_dir, text_ckpt_or_dir)
        max_len = int(cfg.text.max_length if hasattr(cfg, "text") else 64)
        return model, tok, int(model.embed_dim), max_len
    if text_ckpt_or_dir.is_dir() and not (text_ckpt_or_dir / "adapter_model.safetensors").is_file():
        sf = next(text_ckpt_or_dir.glob("*.safetensors"))
        minilm_dir = cfg.text.model_dir if hasattr(cfg, "text") else cfg.retrieval.model_dir
        tok = load_tokenizer(minilm_dir)
        model, _ = MiniLMTextClassifier.load_with_meta(minilm_dir, sf)
        max_len = int(cfg.text.max_length if hasattr(cfg, "text") else 64)
        return model, tok, int(model.embed_dim), max_len
    tok = load_tokenizer(cfg.finetune.base_dir)
    model = load_lora(cfg.finetune, text_ckpt_or_dir)
    return model, tok, MODERNBERT_EMBED_DIM, int(cfg.finetune.max_length)


def train_multiseed(cfg: Config) -> Path:
    """Run all configured scratch (5) & text (3) seeds resumably and write ``experiments/multiseed_summary.csv``."""
    import re

    is_minilm = getattr(getattr(cfg, "text", None), "production_backbone", "modernbert") == "minilm"
    rows: list[dict[str, object]] = []
    # Train or reuse text seeds first so Stage-2 fusion uses frozen embeddings from the median-val text seed.
    text_runs: list[tuple[float, int, Path]] = []
    for s in cfg.finetune_seeds:
        t_dir_parent = cfg.paths.checkpoints / f"text_s{s}" / f"seed{s}"
        if is_minilm:
            cands = (
                sorted(t_dir_parent.glob("epoch*-valauroc-*.safetensors")) if t_dir_parent.is_dir() else []
            )
        else:
            cands = (
                sorted(p for p in t_dir_parent.glob("epoch*-valauroc-*") if p.is_dir())
                if t_dir_parent.is_dir()
                else []
            )
        if cands:
            txt_p = max(cands, key=lambda p: float(re.search(r"valauroc-(\d+(?:\.\d+)?)", p.name)[1]))  # type: ignore[index]
        else:
            txt_p = train_text(cfg, seed=s, log_name=f"text_s{s}", release=False)
        m = re.search(r"valauroc-(\d+(?:\.\d+)?)", txt_p.name)
        auroc = float(m[1]) if m else float("nan")
        rows.append(
            {
                "model": "text",
                "seed": s,
                "val_macro_f1": auroc,
                "val_selection_score": auroc,
                "checkpoint": txt_p.as_posix(),
            }
        )
        text_runs.append((auroc, int(s), txt_p))

    # Select median-val text seed cleanly (ties broken by seed) so Stage-2 fusion matches the released text encoder!
    text_runs.sort(key=lambda item: (item[0], item[1]))
    _, _, best_text_path = text_runs[len(text_runs) // 2]
    from trilens.models.text import aggregate_window_text, score_and_embed_strings
    from trilens.pipeline.rules import load_rules
    from trilens.pipeline.triage import _filter_strings_for_text

    tr = load_windows(cfg, ("train",), purpose="multiseed-fusion-train")
    va = load_windows(cfg, ("val",), purpose="multiseed-fusion-val")
    rules_cfg = load_rules()
    tr_fstrs = [_filter_strings_for_text(rules_cfg, list(x or [])) for x in tr.meta["strings"].to_list()]
    va_fstrs = [_filter_strings_for_text(rules_cfg, list(x or [])) for x in va.meta["strings"].to_list()]
    t_mod, tok, t_dim, t_max_len = _load_text_checkpoint(cfg, best_text_path)
    for p in t_mod.parameters():
        p.requires_grad_(False)
    uniq = sorted({s for ss in tr_fstrs + va_fstrs for s in ss})
    s_lg, s_emb = score_and_embed_strings(t_mod, tok, uniq, t_max_len)  # type: ignore[arg-type]
    lg_map = dict(zip(uniq, s_lg.tolist(), strict=True))
    emb_map = dict(zip(uniq, s_emb, strict=True))

    def _agg(fstrs: list[list[str]]) -> tuple[np.ndarray, np.ndarray]:
        zt = np.zeros((len(fstrs), t_dim), dtype=np.float32)
        ht = np.zeros(len(fstrs), dtype=bool)
        for i, ss in enumerate(fstrs):
            if not ss:
                continue
            _, _, z_i = aggregate_window_text(
                np.array([lg_map[x] for x in ss], dtype=np.float32),
                np.stack([emb_map[x] for x in ss], axis=0),
                embed_dim=t_dim,
            )
            zt[i], ht[i] = z_i, True
        return zt, ht

    zt_tr, ht_tr = _agg(tr_fstrs)
    zt_va, ht_va = _agg(va_fstrs)

    for s in cfg.scratch_seeds:
        ssl_ckpt = cfg.paths.checkpoints / "ssl" / f"conn_mem_seed{s}.safetensors"
        if not ssl_ckpt.exists():
            train_ssl(cfg, seed=s, model_kind="conn")

        def _find_best(base: Path) -> Path | None:
            if not base.is_dir():
                return None
            files = sorted(base.glob("*.safetensors"))
            if not files:
                return None
            return max(
                files,
                key=lambda p: json.loads(p.with_suffix(".json").read_text()).get(
                    "val_selection_score",
                    json.loads(p.with_suffix(".json").read_text()).get("val_auroc", 0.0),
                ),
            )

        conn_ckpt = _find_best(cfg.paths.checkpoints / f"conn_s{s}" / f"seed{s}") or train_conn(
            cfg,
            seed=s,
            ssl_init=ssl_ckpt,
            log_name=f"conn_s{s}",
            release=False,
            train_ws=tr,
            val_ws=va,
        )
        img_ckpt = _find_best(cfg.paths.checkpoints / f"image_s{s}" / f"seed{s}") or train_image(
            cfg,
            seed=s,
            log_name=f"image_s{s}",
            release=False,
            train_ws=tr,
            val_ws=va,
        )
        t1_ckpt = _find_best(cfg.paths.checkpoints / f"tier1_s{s}" / f"seed{s}") or train_tier1(
            cfg,
            seed=s,
            log_name=f"tier1_s{s}",
            release=False,
            train_ws=tr,
            val_ws=va,
        )
        cm, _ = ConnTransformer.load(conn_ckpt)
        im, _ = TrafficImageCNN.load(img_ckpt)
        fus_ckpt = _find_best(cfg.paths.checkpoints / f"fusion_s{s}" / f"seed{s}") or train_fusion(
            cfg,
            seed=s,
            conn_model=cm,
            image_model=im,
            z_text_tr=zt_tr,
            z_text_va=zt_va,
            has_text_tr=ht_tr,
            has_text_va=ht_va,
            log_name=f"fusion_s{s}",
            release=False,
            train_ws=tr,
            val_ws=va,
        )

        for mname, ckpt_p in (
            ("conn", conn_ckpt),
            ("image", img_ckpt),
            ("tier1", t1_ckpt),
            ("fusion", fus_ckpt),
        ):
            meta = json.loads(ckpt_p.with_suffix(".json").read_text(encoding="utf-8"))
            score = meta.get("val_selection_score", meta.get("val_auroc", meta.get("val_macro_f1")))
            f1_or_auc = meta.get("val_macro_f1", meta.get("val_auroc"))
            rows.append(
                {
                    "model": mname,
                    "seed": s,
                    "val_macro_f1": float(f1_or_auc),
                    "val_selection_score": float(score),
                    "checkpoint": ckpt_p.as_posix(),
                }
            )

    out = cfg.paths.experiments / "multiseed_summary.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows).write_csv(out)
    return out


def run_ofat_sweeps(
    cfg: Config,
    seed: int = 7,
    include_text: bool = True,
    *,
    conn_epochs: int | None = None,
) -> dict[str, Path]:
    """Execute matched-epoch OFAT sweeps (Conn 12 runs, Text 5 runs, kNN OOD sweep) strictly on ``train + val``."""
    import re

    sweep_dir = cfg.paths.experiments / "sweeps"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    ssl_ckpt = cfg.paths.checkpoints / "ssl" / f"conn_mem_seed{seed}.safetensors"
    if not ssl_ckpt.exists():
        train_ssl(cfg, seed=seed, model_kind="conn")

    tr = load_windows(cfg, ("train",), purpose="ofat-sweep-train")
    va = load_windows(cfg, ("val",), purpose="ofat-sweep-val")

    # ALL Conn OFAT runs (anchor + sweeps) share the EXACT SAME epoch count & OneCycleLR schedule!
    matched_ep = int(conn_epochs if conn_epochs is not None else cfg.scratch.epochs)
    conn_grid: list[tuple[str, dict[str, object]]] = [
        (
            "anchor_adamw_1.5e-4_la1_sup01",
            {"lr_override": 1.5e-4, "tau_la": 1.0, "supcon_weight": 0.1, "use_swa": False},
        ),
        ("lr_7.5e-5", {"lr_override": 7.5e-5, "use_swa": False}),
        ("lr_3e-4", {"lr_override": 3e-4, "use_swa": False}),
        ("opt_sgd_1e-2", {"optimizer_name": "sgd", "lr_override": 1e-2, "use_swa": False}),
        ("loss_inv_freq_ce", {"loss_mode": "inv_freq_ce", "lr_override": 1.5e-4, "use_swa": False}),
        ("loss_la0_unweighted", {"tau_la": 0.0, "lr_override": 1.5e-4, "use_swa": False}),
        ("loss_la05", {"tau_la": 0.5, "lr_override": 1.5e-4, "use_swa": False}),
        ("loss_focal_g2", {"loss_mode": "focal", "lr_override": 1.5e-4, "use_swa": False}),
        ("loss_nosupcon", {"supcon_weight": 0.0, "lr_override": 1.5e-4, "use_swa": False}),
        ("aug_drop00", {"event_dropout_override": 0.0, "lr_override": 1.5e-4, "use_swa": False}),
        ("aug_drop02", {"event_dropout_override": 0.2, "lr_override": 1.5e-4, "use_swa": False}),
        ("reg_swa_active", {"lr_override": 1.5e-4, "use_swa": True, "min_epochs_override": matched_ep}),
    ]
    conn_results = []
    for name, kw in conn_grid:
        ckpt = train_conn(
            cfg,
            epochs=matched_ep,
            seed=seed,
            ssl_init=ssl_ckpt,
            log_name=f"sweep_conn_{name}",
            release=False,
            train_ws=tr,
            val_ws=va,
            **kw,  # type: ignore[arg-type]
        )
        meta = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
        conn_results.append(
            {
                "name": name,
                "params": kw,
                "epochs_budget": matched_ep,
                "selected_epoch": int(meta["epoch"]),
                "val_macro_f1": round(float(meta["val_macro_f1"]), 4),
                "val_selection_score": round(float(meta.get("val_selection_score", 0.0)), 4),
                "checkpoint": ckpt.as_posix(),
            }
        )
    out_conn = sweep_dir / "conn_ofat.json"
    write_json(out_conn, {"seed": seed, "matched_epochs": matched_ep, "runs": conn_results})
    outputs = {"conn": out_conn}

    if include_text:
        is_minilm = getattr(getattr(cfg, "text", None), "production_backbone", "modernbert") == "minilm"
        if is_minilm:
            hn_max = int(getattr(cfg.strings, "hard_neg_train", 550))
            text_grid: list[tuple[str, dict[str, object]]] = [
                (
                    f"anchor_minilm_l2_lr5e-4_hn{hn_max}",
                    {"unfreeze_layers": 2, "lr_override": 5e-4, "max_hard_negs": hn_max},
                ),
                ("minilm_l0_frozen", {"unfreeze_layers": 0, "lr_override": 1e-3}),
                ("minilm_l1", {"unfreeze_layers": 1, "lr_override": 5e-4}),
                ("minilm_l4", {"unfreeze_layers": 4, "lr_override": 2e-4}),
                ("minilm_lr2e-4", {"unfreeze_layers": 2, "lr_override": 2e-4}),
                ("minilm_hneg0", {"unfreeze_layers": 2, "lr_override": 5e-4, "max_hard_negs": 0}),
            ]
        else:
            text_grid = [
                ("lora_r4", {"lora_r": 4}),
                ("lora_r8", {"lora_r": 8}),
                ("lr_2e-4", {"lr_override": 2e-4}),
                ("hneg_0", {"max_hard_negs": 0}),
                ("hneg_150", {"max_hard_negs": 150}),
            ]
        text_results = []
        for name, kw in text_grid:
            t_p = train_text(cfg, seed=seed, log_name=f"sweep_text_{name}", release=False, **kw)  # type: ignore[arg-type]
            m = re.search(r"valauroc-(\d+(?:\.\d+)?)", t_p.name)
            text_results.append(
                {
                    "name": name,
                    "params": kw,
                    "val_auroc": float(m[1]) if m else float("nan"),
                    "checkpoint": t_p.as_posix(),
                }
            )
        out_text = sweep_dir / "text_ofat.json"
        write_json(
            out_text,
            {"seed": seed, "backbone": "minilm" if is_minilm else "modernbert", "runs": text_results},
        )
        outputs["text"] = out_text

    # kNN OOD inference sweep (0 retrain cost): k in {5, 10, 20, 50}, cosine vs euclidean, z_fused vs stage1_concat.
    rel = cfg.paths.checkpoints / "release"
    if (rel / "manifest.json").is_file():
        manifest = ReleaseManifest.model_validate_json((rel / "manifest.json").read_text(encoding="utf-8"))
        if manifest.conn and manifest.image and manifest.fusion:
            cm, _ = ConnTransformer.load(
                rel / next(f.file for f in manifest.conn.files if f.file.endswith(".safetensors"))
            )
            im, _ = TrafficImageCNN.load(
                rel / next(f.file for f in manifest.image.files if f.file.endswith(".safetensors"))
            )
            fm, _ = DecoupledFusionModule.load(
                rel / next(f.file for f in manifest.fusion.files if f.file.endswith(".safetensors"))
            )
            zc_tr, zc_va = predict_conn(cm, tr, embed=True), predict_conn(cm, va, embed=True)
            r_tr, s_tr, _ = _load_images_for_ws(cfg, tr)
            r_va, s_va, _ = _load_images_for_ws(cfg, va)
            zi_tr, zi_va = (
                predict_image(im, r_tr, s_tr, embed=True),
                predict_image(im, r_va, s_va, embed=True),
            )
            pres_tr = np.stack(
                [np.ones(len(tr), bool), np.zeros(len(tr), bool), np.ones(len(tr), bool)], axis=1
            )
            pres_va = np.stack(
                [np.ones(len(va), bool), np.zeros(len(va), bool), np.ones(len(va), bool)], axis=1
            )
            with torch.inference_mode():
                _, zf_tr = fm(
                    torch.from_numpy(zc_tr),
                    torch.zeros(len(tr), cfg.fusion.text_dim),
                    torch.from_numpy(zi_tr),
                    torch.from_numpy(pres_tr),
                )
                _, zf_va = fm(
                    torch.from_numpy(zc_va),
                    torch.zeros(len(va), cfg.fusion.text_dim),
                    torch.from_numpy(zi_va),
                    torch.from_numpy(pres_va),
                )
            zf_tr_np, zf_va_np = zf_tr.cpu().numpy(), zf_va.cpu().numpy()
            cat_raw_tr, cat_raw_va = (
                np.concatenate([zc_tr, zi_tr], axis=1),
                np.concatenate([zc_va, zi_va], axis=1),
            )
            cat_l2_tr, cat_l2_va = (
                stage1_concat_embeddings(zc_tr, zi_tr),
                stage1_concat_embeddings(zc_va, zi_va),
            )
            unk = (va.y == UNKNOWN).astype(int)
            n_ev_va = np.array([len(e) for e in va.events], dtype=np.int64)
            knn_rows = []
            for rep_name, ref_e, qry_e in (
                ("z_fused", zf_tr_np, zf_va_np),
                ("stage1_concat_l2", cat_l2_tr, cat_l2_va),
                ("concat_conn_img_raw", cat_raw_tr, cat_raw_va),
            ):
                sp = "stage1_concat" if rep_name == "stage1_concat_l2" else "fused"
                for metric in ("cosine", "euclidean"):
                    for k_val in (5, 10, 20, 50):
                        knn_m = DeepKNN(k=k_val, metric=metric, space=sp).fit(ref_e)
                        scores = knn_m.score(qry_e, n_events=n_ev_va if sp == "stage1_concat" else None)
                        auroc = float(roc_auc_score(unk, scores)) if unk.any() else float("nan")
                        knn_rows.append(
                            {"repr": rep_name, "metric": metric, "k": k_val, "val_ood_auroc": round(auroc, 4)}
                        )
            out_knn = sweep_dir / "knn_ofat.json"
            write_json(out_knn, {"seed": seed, "runs": knn_rows})
            outputs["knn"] = out_knn
    return outputs


def run_ofat_multiseed_top4(
    cfg: Config,
    seeds: tuple[int, ...] = (7, 42, 101),
    *,
    conn_epochs: int | None = None,
) -> Path:
    """Replicate the top-4 Conn OFAT configs across ``seeds`` strictly on ``train + val`` (never mutates release)."""
    if not seeds:
        raise ValueError("at least one seed is required for run_ofat_multiseed_top4")
    sweep_dir = cfg.paths.experiments / "sweeps"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    tr = load_windows(cfg, ("train",), purpose="ofat-multiseed-train")
    va = load_windows(cfg, ("val",), purpose="ofat-multiseed-val")
    matched_ep = int(conn_epochs if conn_epochs is not None else cfg.scratch.epochs)

    top4_grid: list[tuple[str, dict[str, object]]] = [
        (
            "anchor_adamw_1.5e-4_la1_sup01",
            {"lr_override": 1.5e-4, "tau_la": 1.0, "supcon_weight": 0.1, "use_swa": False},
        ),
        ("loss_inv_freq_ce", {"loss_mode": "inv_freq_ce", "lr_override": 1.5e-4, "use_swa": False}),
        ("lr_3e-4", {"lr_override": 3e-4, "use_swa": False}),
        ("aug_drop00", {"event_dropout_override": 0.0, "lr_override": 1.5e-4, "use_swa": False}),
    ]
    per_run: list[dict[str, object]] = []
    by_cfg: dict[str, list[dict[str, object]]] = {name: [] for name, _ in top4_grid}
    for s in seeds:
        ssl_ckpt = cfg.paths.checkpoints / "ssl" / f"conn_mem_seed{s}.safetensors"
        if not ssl_ckpt.exists():
            train_ssl(cfg, seed=s, model_kind="conn")
        for name, kw in top4_grid:
            ckpt = train_conn(
                cfg,
                epochs=matched_ep,
                seed=s,
                ssl_init=ssl_ckpt,
                log_name=f"sweep_conn_ms_{name}_s{s}",
                release=False,
                train_ws=tr,
                val_ws=va,
                **kw,  # type: ignore[arg-type]
            )
            meta = json.loads(ckpt.with_suffix(".json").read_text(encoding="utf-8"))
            rec = {
                "config": name,
                "seed": int(s),
                "epochs_budget": matched_ep,
                "selected_epoch": int(meta["epoch"]),
                "val_macro_f1": round(float(meta["val_macro_f1"]), 4),
                "val_selection_score": round(float(meta.get("val_selection_score", 0.0)), 4),
                "checkpoint": ckpt.as_posix(),
            }
            per_run.append(rec)
            by_cfg[name].append(rec)

    summary = []
    for name, _ in top4_grid:
        f1s = [float(r["val_macro_f1"]) for r in by_cfg[name]]
        sels = [float(r["val_selection_score"]) for r in by_cfg[name]]
        summary.append(
            {
                "config": name,
                "n_seeds": len(f1s),
                "val_macro_f1_mean": round(float(np.mean(f1s)), 4),
                "val_macro_f1_std": round(float(np.std(f1s)), 4),
                "val_selection_score_mean": round(float(np.mean(sels)), 4),
                "val_selection_score_std": round(float(np.std(sels)), 4),
            }
        )
    out = sweep_dir / "conn_ofat_multiseed_top4.json"
    write_json(
        out,
        stamp(
            cfg,
            seeds=[int(s) for s in seeds],
            matched_epochs=matched_ep,
            release_checkpoints_mutated=False,
            summary=summary,
            runs=per_run,
        ),
    )
    return out


# ---------------------------------------------------------------- ablation checkpoints (A4, A8)


def train_joint_fusion_ablation(
    cfg: Config,
    conn_model: ConnTransformer,
    image_model: TrafficImageCNN,
    z_text_tr: np.ndarray,
    has_text_tr: np.ndarray,
    tr: WindowSet,
    epochs: int = 20,
    seed: int = 7,
    out_path: Path | None = None,
    *,
    va: WindowSet | None = None,
    z_text_va: np.ndarray | None = None,
    has_text_va: np.ndarray | None = None,
) -> Path:
    """Train fair Ablation A4 ``JointFusionAblation`` (matched epochs, val early stopping, Bias+Temp calibration)."""
    from safetensors.torch import save_file

    from trilens.evaluation.calibration import fit_validated_calibrator
    from trilens.evaluation.lofo import host_hour_clusters
    from trilens.pipeline.triage import apply_calibrated_logits, traffic_disagreement

    make_repeatable(seed, cfg.threads)
    Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger).require("windows", tr.meta["window_id"].to_list())
    names = classes(cfg)
    fc = cfg.fusion
    zc_tr = predict_conn(conn_model, tr, embed=True)
    r_tr, s_tr, _ = _load_images_for_ws(cfg, tr)
    zi_tr = predict_image(image_model, r_tr, s_tr, embed=True)
    pres_tr = np.stack(
        [np.ones(len(tr), dtype=bool), has_text_tr.astype(bool), np.ones(len(tr), dtype=bool)], axis=1
    )

    has_val = va is not None and z_text_va is not None and has_text_va is not None
    if has_val:
        assert va is not None and z_text_va is not None and has_text_va is not None
        zc_va = predict_conn(conn_model, va, embed=True)
        r_va, s_va, _ = _load_images_for_ws(cfg, va)
        zi_va = predict_image(image_model, r_va, s_va, embed=True)
        pres_va = np.stack(
            [np.ones(len(va), dtype=bool), has_text_va.astype(bool), np.ones(len(va), dtype=bool)], axis=1
        )

    model = JointFusionAblation(
        d_conn=zc_tr.shape[1],
        d_text_raw=z_text_tr.shape[1],
        d_img=zi_tr.shape[1],
        d_model=fc.d_model,
        n_classes=len(names),
        dropout=fc.dropout,
        p_drop_text=fc.p_drop_text,
        p_drop_img=fc.p_drop_img,
    )
    counts = np.bincount(tr.y, minlength=len(names)).astype(np.float64)
    log_prior_np, present_cls = _class_log_priors(counts)
    log_prior_t = torch.tensor(log_prior_np, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=fc.lr, weight_decay=fc.weight_decay)
    rng = np.random.default_rng(seed)
    bs = fc.batch_size
    best_sel = -1.0
    best_epoch = epochs
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(tr))
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            yb = torch.from_numpy(tr.y[idx])
            fused_lg, pv_lg = model(
                torch.from_numpy(zc_tr[idx]),
                torch.from_numpy(z_text_tr[idx]),
                torch.from_numpy(zi_tr[idx]),
                torch.from_numpy(pres_tr[idx]),
            )
            loss = logit_adjusted_ce(fused_lg, yb, log_prior_t, fc.tau_la, None)
            for v in range(3):
                loss = loss + 0.3 * logit_adjusted_ce(pv_lg[:, v], yb, log_prior_t, fc.tau_la, None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        if has_val:
            assert va is not None and z_text_va is not None
            model.eval()
            with torch.inference_mode():
                va_lg, _ = model(
                    torch.from_numpy(zc_va),
                    torch.from_numpy(z_text_va),
                    torch.from_numpy(zi_va),
                    torch.from_numpy(pres_va),
                )
            s_sel, _, _, _ = _composite_selection_score(
                va_lg.cpu().numpy(),
                va.y,
                len(names),
                log_prior_np,
                fc.tau_la,
                None,
                cfg.evaluation.ece_bins,
                present_classes=present_cls,
            )
            if s_sel > best_sel:
                best_sel = s_sel
                best_epoch = epoch
                best_state = {k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)

    # Fit matched Bias+Temp calibrators and val-matched delta_traffic on validation (eliminating A4 confounds).
    calibrators_a4: dict[str, object] = {}
    delta_traffic_a4: float | None = None
    if has_val:
        assert va is not None and z_text_va is not None
        model.eval()
        with torch.inference_mode():
            f_va, pv_va = model(
                torch.from_numpy(zc_va),
                torch.from_numpy(z_text_va),
                torch.from_numpy(zi_va),
                torch.from_numpy(pres_va),
            )
        f_va_np, pv_va_np = f_va.cpu().numpy(), pv_va.cpu().numpy()
        va_cl = host_hour_clusters(va.meta, cfg.data.window_seconds)
        kn = va.y != UNKNOWN
        if kn.any():
            for cname, lg_arr in (("fused", f_va_np), ("v0", pv_va_np[:, 0]), ("v2", pv_va_np[:, 2])):
                cfit = fit_validated_calibrator(
                    lg_arr[kn],
                    va.y[kn],
                    clusters=va_cl[kn],
                    log_prior=log_prior_np.tolist(),
                    tau_la=fc.tau_la,
                    l2_bias=cfg.calibration.l2_bias,
                    cv_folds=cfg.calibration.cv_folds,
                    ece_bins=cfg.calibration.ece_bins,
                    max_ece_regression=cfg.calibration.max_ece_regression,
                )
                calibrators_a4[cname] = cfit.model_dump()
            p_v0 = apply_calibrated_logits(pv_va_np[:, 0], calibrators_a4["v0"])  # type: ignore[arg-type]
            p_v2 = apply_calibrated_logits(pv_va_np[:, 2], calibrators_a4["v2"])  # type: ignore[arg-type]
            d_tr_va = traffic_disagreement(p_v0, p_v2)
            ben = va.y == 0
            if ben.any():
                delta_traffic_a4 = float(np.quantile(d_tr_va[ben], 0.99))

    dest = out_path or (cfg.paths.checkpoints / "ablations" / "joint_fusion.safetensors")
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(dest))
    write_json(
        dest.with_suffix(".json"),
        {
            "arch": {
                "d_conn": int(zc_tr.shape[1]),
                "d_text_raw": int(z_text_tr.shape[1]),
                "d_img": int(zi_tr.shape[1]),
                "d_model": int(fc.d_model),
                "n_classes": len(names),
                "dropout": float(fc.dropout),
                "p_drop_text": float(fc.p_drop_text),
                "p_drop_img": float(fc.p_drop_img),
            },
            "classes": names,
            "seed": seed,
            "epochs": epochs,
            "selected_epoch": int(best_epoch),
            "best_val_selection_score": float(best_sel) if has_val else None,
            "tau_la": fc.tau_la,
            "log_prior": log_prior_np.tolist(),
            "calibrators": calibrators_a4,
            "delta_traffic_val_p99": delta_traffic_a4,
            "config_hash": config_hash(cfg),
        },
    )
    return dest


def train_text_frozen_head(
    cfg: Config,
    epochs: int = 10,
    seed: int = 7,
    out_path: Path | None = None,
    *,
    backbone: str = "minilm",
) -> Path:
    """Train Ablation A8 frozen text embeddings + linear head (ledger-verified; MiniLM or ModernBERT)."""
    from safetensors.torch import save_file

    from trilens.models.text import MiniLMTextClassifier, load_base, load_tokenizer, score_and_embed_strings

    make_repeatable(seed, cfg.threads)
    sset = pl.read_parquet(cfg.paths.processed / "strings.parquet")
    tr = sset.filter(pl.col("split") == "train").sort("id")
    va = sset.filter(pl.col("split") == "val").sort("id")
    _require_string_ledger(cfg, tr)

    if backbone == "minilm":
        mdir = cfg.text.model_dir if hasattr(cfg, "text") else cfg.retrieval.model_dir
        tok = load_tokenizer(mdir)
        base: torch.nn.Module = MiniLMTextClassifier(mdir, unfreeze_layers=0).eval()
        max_len = int(cfg.text.max_length if hasattr(cfg, "text") else 64)
        default_name = "minilm_frozen_head.safetensors"
    else:
        tok = load_tokenizer(cfg.finetune.base_dir)
        base = load_base(cfg.finetune.base_dir).eval()
        max_len = int(cfg.finetune.max_length)
        default_name = "text_frozen_head.safetensors"
    for p in base.parameters():
        p.requires_grad_(False)
    _, e_tr = score_and_embed_strings(base, tok, tr["text"].to_list(), max_len)
    _, e_va = score_and_embed_strings(base, tok, va["text"].to_list(), max_len)
    y_tr = tr["label"].to_numpy()
    y_va = va["label"].to_numpy()

    head = torch.nn.Linear(e_tr.shape[1], 2)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    best, best_state = -1.0, None
    for _ in range(epochs):
        perm = rng.permutation(len(e_tr))
        for i in range(0, len(perm), 64):
            idx = perm[i : i + 64]
            loss = F.cross_entropy(head(torch.from_numpy(e_tr[idx])), torch.from_numpy(y_tr[idx]).long())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.inference_mode():
            p_va = torch.softmax(head(torch.from_numpy(e_va)), dim=-1)[:, 1].numpy()
        auroc = float(roc_auc_score(y_va, p_va))
        if auroc > best:
            best = auroc
            best_state = {k: v.detach().clone().contiguous() for k, v in head.state_dict().items()}

    assert best_state is not None
    dest = out_path or (cfg.paths.checkpoints / "ablations" / default_name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_file(best_state, str(dest))
    write_json(
        dest.with_suffix(".json"),
        {
            "backbone": backbone,
            "in_features": int(e_tr.shape[1]),
            "out_features": 2,
            "val_auroc": best,
            "seed": seed,
            "config_hash": config_hash(cfg),
        },
    )
    return dest


def run_lofo_and_gate_g1(
    cfg: Config,
    *,
    conn_full_ckpt: Path,
    image_full_ckpt: Path,
    text_adapter_dir: Path,
    tier1_full_ckpt: Path | None = None,
    ssl_conn_ckpt: Path | None = None,
    seed: int = 7,
    hgb_summary_path: Path | None = None,
    lofo_epochs: int | None = None,
) -> dict[str, object]:
    """Run match-seed 5-fold LOFO validation strictly on ``train + val`` and evaluate Gate G1 vs HGB.

    Saves ``outputs/eval/lofo_gate_g1.json`` and ``outputs/eval/lofo_oof_seed{seed}.npz`` (including per-fold
    Tier-1 scores & Stage-1 ``[z_conn || z_img]`` kNN distances so ``select_thresholds`` tunes all gates directly
    on the exact release seed without cross-seed transfer drift). Never reads ``report_test``, ``sealed_test``,
    or ``UWF-ZeekData24``.
    """
    from sklearn.metrics import f1_score as sk_f1

    from trilens.evaluation.calibration import (
        fit_binary_calibration,
        fit_validated_calibrator,
    )
    from trilens.evaluation.costs import cost_per_1000
    from trilens.evaluation.lofo import (
        LofoSummary,
        evaluate_hybrid_kill_gate,
        host_hour_clusters,
        lofo_fold_views,
        run_hgb_lofo_benchmark,
    )
    from trilens.models.text import aggregate_window_text, score_and_embed_strings
    from trilens.pipeline.rules import load_rules, match
    from trilens.pipeline.triage import (
        OFF,
        _filter_strings_for_text,
        apply_calibrated_logits,
        decide,
        optimize_thresholds_lofo,
        text_disagreement,
        traffic_disagreement,
    )

    tr = load_windows(cfg, ("train",), purpose="lofo-train")
    va = load_windows(cfg, ("val",), purpose="lofo-val")
    ledger = Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger)
    names = classes(cfg)
    n_cls = len(names)
    va_clusters = host_hour_clusters(va.meta, cfg.data.window_seconds)
    va_groups = va.meta["group"].to_numpy()
    val_inj_mask = va_groups == f"attack:{cfg.data.validation_family}"
    benign_va = va.y == 0
    rules_cfg = load_rules()
    va_peaks = (
        va.periodicity_peak
        if va.periodicity_peak is not None
        else (
            va.meta["periodicity_peak"].fill_null(0.0).to_numpy().astype(np.float32)
            if "periodicity_peak" in va.meta.columns
            else np.zeros(len(va), dtype=np.float32)
        )
    )
    va_outbound_nodns = detect_outbound_upload_nodns(va.events)
    va_t1_feats = extract_tier1_features(va.events, va.context, va_peaks)

    def _rule_hits(ws: WindowSet) -> list[list[str]]:
        out_r = []
        for ss, host in ws.meta.select("strings", "orig_h").iter_rows():
            hits = match(rules_cfg, list(ss or []), host)
            out_r.append(
                [
                    f"{r.id}:{r.action}:{getattr(r, 'family_hint', None) or ''}"
                    if getattr(r, "family_hint", None)
                    else f"{r.id}:{r.action}"
                    for r in hits
                ]
            )
        return out_r

    va_rules = _rule_hits(va)

    # 1. Calibrate Stage-1 text on strings val & cache frozen embeddings (384-d MiniLM or 768-d ModernBERT) ONCE.
    txt_model, tok, t_dim, t_max_len = _load_text_checkpoint(cfg, text_adapter_dir)
    for p in txt_model.parameters():
        p.requires_grad_(False)
    assert_encoders_frozen(txt_model)

    sva = pl.read_parquet(cfg.paths.processed / "strings.parquet").filter(pl.col("split") == "val").sort("id")
    raw_lg_s, _ = score_and_embed_strings(txt_model, tok, sva["text"].to_list(), t_max_len)  # type: ignore[arg-type]
    sy = sva["label"].to_numpy()
    pi_str = float(np.clip(sy.mean(), 0.05, 0.95))
    bfit = fit_binary_calibration(
        raw_lg_s,
        sy,
        l2_bias=cfg.calibration.l2_bias,
        ece_bins=cfg.calibration.ece_bins,
        max_ece_regression=cfg.calibration.max_ece_regression,
    )

    tr_fstrs = [_filter_strings_for_text(rules_cfg, list(x or [])) for x in tr.meta["strings"].to_list()]
    va_fstrs = [_filter_strings_for_text(rules_cfg, list(x or [])) for x in va.meta["strings"].to_list()]
    uniq_strs = sorted({s for ss in tr_fstrs + va_fstrs for s in ss})
    str_lg_map: dict[str, float] = {}
    str_emb_map: dict[str, np.ndarray] = {}
    if uniq_strs:
        u_lg, u_emb = score_and_embed_strings(txt_model, tok, uniq_strs, t_max_len)  # type: ignore[arg-type]
        for s_k, lg_k, emb_k in zip(uniq_strs, u_lg, u_emb, strict=True):
            str_lg_map[s_k] = float(lg_k)
            str_emb_map[s_k] = emb_k

    def _agg_ws_text(fstrs: list[list[str]], beta: float) -> tuple[np.ndarray, np.ndarray]:
        q_arr = np.full(len(fstrs), np.nan, dtype=np.float64)
        z_arr = np.zeros((len(fstrs), t_dim), dtype=np.float32)
        for i, ss in enumerate(fstrs):
            if not ss:
                continue
            lgs = np.array([str_lg_map[s] for s in ss], dtype=np.float32)
            embs = np.stack([str_emb_map[s] for s in ss], axis=0)
            q_i, _, z_i = aggregate_window_text(lgs, embs, bfit.temperature, bfit.bias, beta, embed_dim=t_dim)
            q_arr[i], z_arr[i] = q_i, z_i
        return q_arr, z_arr

    q_tr_0, zt_tr_full = _agg_ws_text(tr_fstrs, 0.0)
    ht_tr_full = ~np.isnan(q_tr_0)
    q_va_by_beta: dict[float, np.ndarray] = {}
    zt_va_full = np.zeros((len(va), t_dim), dtype=np.float32)
    for b_idx, beta in enumerate(cfg.pipeline.text_length_beta_grid):
        qb, zb = _agg_ws_text(va_fstrs, float(beta))
        q_va_by_beta[float(beta)] = qb
        if b_idx == 0:
            zt_va_full = zb
    ht_va_full = ~np.isnan(q_va_by_beta[float(cfg.pipeline.text_length_beta_grid[0])])

    def _eval_fold(
        fold_name: str,
        tr_f: WindowSet,
        va_f: WindowSet,
        conn_p: Path,
        img_p: Path,
        t1_p_ckpt: Path | None,
        zt_tr_f: np.ndarray,
        ht_tr_f: np.ndarray,
        present_cls: list[int],
    ) -> dict[str, object]:
        cm, cmeta = ConnTransformer.load(conn_p)
        im, imeta = TrafficImageCNN.load(img_p)
        fus_dir = cfg.paths.checkpoints / f"lofo_fus_{fold_name}_s{seed}" / f"seed{seed}"
        existing_f = sorted(fus_dir.glob("*.safetensors")) if fus_dir.is_dir() else []
        if existing_f and (fus_dir / "ood_knn_bank.npz").is_file():
            fus_p = max(
                existing_f,
                key=lambda p: json.loads(p.with_suffix(".json").read_text()).get("val_selection_score", 0.0),
            )
        else:
            fus_p = train_fusion(
                cfg,
                seed=seed,
                conn_model=cm,
                image_model=im,
                z_text_tr=zt_tr_f,
                z_text_va=zt_va_full,
                has_text_tr=ht_tr_f,
                has_text_va=ht_va_full,
                log_name=f"lofo_fus_{fold_name}_s{seed}",
                release=False,
                train_ws=tr_f,
                val_ws=va_f,
            )
        fm, fmeta = DecoupledFusionModule.load(fus_p)
        knn = DeepKNN.load(fus_p.parent / "ood_knn_bank.npz")

        if t1_p_ckpt is not None and t1_p_ckpt.is_file():
            t1_mod, _ = Tier1MLP.load(t1_p_ckpt)
            with torch.inference_mode():
                t1_probs_f = (
                    torch.sigmoid(t1_mod(torch.from_numpy(va_t1_feats))).cpu().numpy().astype(np.float32)
                )
        else:
            t1_probs_f = np.ones(len(va_f), dtype=np.float32)

        c_lg, zc = predict_conn(cm, va_f, return_both=True)
        r_va, s_va, _ = _load_images_for_ws(cfg, va_f)
        i_lg, zi = predict_image(im, r_va, s_va, return_both=True)
        pres = np.stack([np.ones(len(va_f), dtype=bool), ht_va_full, np.ones(len(va_f), dtype=bool)], axis=1)
        with torch.inference_mode():
            f_lg_t, zf_t = fm(
                torch.from_numpy(zc),
                torch.from_numpy(zt_va_full),
                torch.from_numpy(zi),
                torch.from_numpy(pres),
            )
            f_lg, zf = f_lg_t.cpu().numpy(), zf_t.cpu().numpy()

        # Mask absent LOFO class logits cleanly before calibration.
        absent = [c for c in range(n_cls) if c not in present_cls]
        kn = va_f.y != UNKNOWN

        def _cal_probs(lg: np.ndarray, meta_obj: object) -> np.ndarray:
            tau = float(getattr(meta_obj, "tau_la", 0.0))
            lp = getattr(meta_obj, "log_prior", None)
            fit = fit_validated_calibrator(
                lg[kn],
                va_f.y[kn],
                clusters=va_clusters[kn],
                log_prior=lp,
                tau_la=tau,
                l2_bias=cfg.calibration.l2_bias,
                cv_folds=cfg.calibration.cv_folds,
                ece_bins=cfg.calibration.ece_bins,
                max_ece_regression=cfg.calibration.max_ece_regression,
            )
            p = apply_calibrated_logits(lg, fit.model_dump())
            if absent:
                p[:, absent] = 0.0
                p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
            return p

        p_conn = _cal_probs(c_lg, cmeta)
        p_img = _cal_probs(i_lg, imeta)
        p_fus = _cal_probs(f_lg, fmeta)
        n_ev_va_f = np.array([len(e) for e in va_f.events], dtype=np.int64)
        ood_d = (
            knn.score(stage1_concat_embeddings(zc, zi), n_events=n_ev_va_f).astype(np.float64)
            if knn.space == "stage1_concat"
            else knn.score(zf).astype(np.float64)
        )
        d_tr = traffic_disagreement(p_conn, p_img)
        q_tr = 0.5 * ((1.0 - p_conn[:, 0]) + (1.0 - p_img[:, 0]))
        return {
            "p_conn": p_conn,
            "p_img": p_img,
            "p_fus": p_fus,
            "ood_d": ood_d,
            "d_tr": d_tr,
            "q_tr": q_tr,
            "t1_probs": t1_probs_f,
            "fusion_ckpt": fus_p.as_posix(),
        }

    # 2. Evaluate full-train release seed (provides known_macro_f1 + val(injection) unseen slice).
    full_res = _eval_fold(
        "full",
        tr,
        va,
        conn_full_ckpt,
        image_full_ckpt,
        tier1_full_ckpt,
        zt_tr_full,
        ht_tr_full,
        list(range(n_cls)),
    )

    # 3. Run all 5 LOFO folds strictly on train + val (resumable if fold ckpt already exists).
    fold_results: dict[str, dict[str, object]] = {"full": full_res}
    for fam in cfg.data.known_families:
        tr_f, va_f, fam_idx = lofo_fold_views(tr, va, fam, cfg)
        keep_mask = tr.y != fam_idx
        present_cls = [c for c in range(n_cls) if c != fam_idx]

        conn_dir = cfg.paths.checkpoints / f"lofo_conn_{fam}_s{seed}" / f"seed{seed}"
        existing_c = sorted(conn_dir.glob("*.safetensors")) if conn_dir.is_dir() else []
        if existing_c:
            c_ckpt = max(
                existing_c,
                key=lambda p: json.loads(p.with_suffix(".json").read_text()).get("val_selection_score", 0.0),
            )
        else:
            c_ckpt = train_conn(
                cfg,
                epochs=lofo_epochs,
                seed=seed,
                ssl_init=ssl_conn_ckpt,
                log_name=f"lofo_conn_{fam}_s{seed}",
                release=False,
                train_ws=tr_f,
                val_ws=va_f,
            )

        img_dir = cfg.paths.checkpoints / f"lofo_img_{fam}_s{seed}" / f"seed{seed}"
        existing_i = sorted(img_dir.glob("*.safetensors")) if img_dir.is_dir() else []
        if existing_i:
            i_ckpt = max(
                existing_i,
                key=lambda p: json.loads(p.with_suffix(".json").read_text()).get("val_selection_score", 0.0),
            )
        else:
            i_ckpt = train_image(
                cfg,
                epochs=lofo_epochs,
                seed=seed,
                log_name=f"lofo_img_{fam}_s{seed}",
                release=False,
                train_ws=tr_f,
                val_ws=va_f,
            )

        t1_dir = cfg.paths.checkpoints / f"lofo_t1_{fam}_s{seed}" / f"seed{seed}"
        existing_t1 = sorted(t1_dir.glob("*.safetensors")) if t1_dir.is_dir() else []
        if existing_t1:
            t1_ckpt = max(
                existing_t1,
                key=lambda p: json.loads(p.with_suffix(".json").read_text()).get("val_auroc", 0.0),
            )
        else:
            t1_ckpt = train_tier1(
                cfg,
                seed=seed,
                release=False,
                log_name=f"lofo_t1_{fam}_s{seed}",
                train_ws=tr_f,
                val_ws=va_f,
            )

        fold_results[fam] = _eval_fold(
            fam,
            tr_f,
            va_f,
            c_ckpt,
            i_ckpt,
            t1_ckpt,
            zt_tr_full[keep_mask],
            ht_tr_full[keep_mask],
            present_cls,
        )

    # 4. Pool full val + 5 LOFO held-out family slices (332 unknowns across 6 families!) & optimize thresholds!
    pool_p = [full_res["p_fus"]]
    pool_y = [va.y]
    pool_cl = [va_clusters]
    pool_ood = [full_res["ood_d"]]
    pool_dtr = [full_res["d_tr"]]
    pool_qtr = [full_res["q_tr"]]
    pool_t1 = [full_res["t1_probs"]]
    pool_peaks = [va_peaks]
    pool_outb = [va_outbound_nodns]
    pool_rules = list(va_rules)
    pool_wstrs = list(va_fstrs)
    pool_qtx: dict[float, list[np.ndarray]] = {b: [arr] for b, arr in q_va_by_beta.items()}

    for fam in cfg.data.known_families:
        fam_idx = names.index(fam)
        unseen_m = va.y == fam_idx
        fr = fold_results[fam]
        pool_p.append(fr["p_fus"][unseen_m])
        pool_y.append(np.full(int(unseen_m.sum()), UNKNOWN, dtype=np.int64))
        pool_cl.append(va_clusters[unseen_m])
        pool_ood.append(fr["ood_d"][unseen_m])
        pool_dtr.append(fr["d_tr"][unseen_m])
        pool_qtr.append(fr["q_tr"][unseen_m])
        pool_t1.append(fr["t1_probs"][unseen_m])
        pool_peaks.append(va_peaks[unseen_m])
        pool_outb.append(va_outbound_nodns[unseen_m])
        pool_rules.extend([va_rules[int(i)] for i in np.flatnonzero(unseen_m)])
        pool_wstrs.extend([va_fstrs[int(i)] for i in np.flatnonzero(unseen_m)])
        for b, arr in q_va_by_beta.items():
            pool_qtx[b].append(arr[unseen_m])

    p_pool = np.concatenate(pool_p, axis=0)
    y_pool = np.concatenate(pool_y, axis=0)
    cl_pool = np.concatenate(pool_cl, axis=0)
    ood_pool = np.concatenate(pool_ood, axis=0)
    dtr_pool = np.concatenate(pool_dtr, axis=0)
    qtr_pool = np.concatenate(pool_qtr, axis=0)
    t1_pool = np.concatenate(pool_t1, axis=0)
    peaks_pool = np.concatenate(pool_peaks, axis=0)
    outb_pool = np.concatenate(pool_outb, axis=0)
    qtx_pool = {b: np.concatenate(vs, axis=0) for b, vs in pool_qtx.items()}

    pi_win = float(np.clip((va.y != 0).mean(), 0.02, 0.95))
    s1 = cfg.cost_scenarios.S1
    s0 = cfg.cost_scenarios.S0
    req_argmax = bool(getattr(getattr(cfg, "triage", None), "require_normal_argmax", True))
    tau_tx_fpr = float(getattr(getattr(cfg, "triage", None), "tau_text_high_max_benign_fpr", 0.003))
    tau_tx_space = getattr(getattr(cfg, "triage", None), "tau_text_high_space", "raw")
    tau_tx_floor = float(getattr(getattr(cfg, "triage", None), "tau_text_high", 0.90))
    target_pt_fpr = min(float(cfg.pipeline.benign_false_escalation_budget), 0.015)

    opt_params, cis = optimize_thresholds_lofo(
        p_pool,
        y_pool,
        cl_pool,
        ood_pool,
        dtr_pool,
        qtx_pool,
        qtr_pool,
        pool_rules,
        tier1_probs=t1_pool,
        periodicity_peak=peaks_pool,
        window_strings=pool_wstrs,
        outbound_upload_nodns=outb_pool,
        budget=cfg.pipeline.benign_false_escalation_budget,
        max_point_fpr=target_pt_fpr,
        fpr_quantile=cfg.pipeline.benign_fpr_bootstrap_quantile,
        pi_str=pi_str,
        pi_win=pi_win,
        tau_text_high_max_benign_fpr=tau_tx_fpr,
        tau_text_high_space=tau_tx_space,
        tau_text_high_floor=tau_tx_floor,
        require_normal_argmax=req_argmax,
        costs=s1,
        class_names=names,
        min_known_recall_t1=cfg.tier1.min_known_recall,
        min_lofo_recall_t1=cfg.tier1.min_lofo_recall,
        seed=seed,
    )

    # Save pooled LOFO OOF arrays strictly pickle-free (dtype=np.str_, allow_pickle=False) for select_thresholds().
    oof_path = cfg.paths.outputs / "eval" / f"lofo_oof_seed{seed}.npz"
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    save_dict: dict[str, object] = {
        "probs_fused": p_pool,
        "y": y_pool,
        "clusters": np.asarray(cl_pool, dtype=np.str_),
        "ood_distance": ood_pool,
        "d_traffic": dtr_pool,
        "q_traffic": qtr_pool,
        "tier1_probs": t1_pool,
        "periodicity_peak": peaks_pool,
        "outbound_upload_nodns": outb_pool,
        "rules_json": np.asarray([json.dumps(list(r)) for r in pool_rules], dtype=np.str_),
        "window_strings_json": np.asarray([json.dumps(list(ws_i)) for ws_i in pool_wstrs], dtype=np.str_),
    }
    for i, b in enumerate(cfg.pipeline.text_length_beta_grid):
        save_dict[f"q_text_b{i}"] = qtx_pool[float(b)]
    np.savez_compressed(oof_path, **save_dict)  # type: ignore[arg-type]

    # 5. Compute per-family LOFO metrics for pure-neural TriLens under the tuned operating point.
    beta_sel = float(opt_params["beta_text"])
    q_va_sel = q_va_by_beta[beta_sel]
    q_th_ref = float((full_res["p_fus"][benign_va, 0] < opt_params["theta"]).mean())
    q_lam_ref = (
        float((full_res["ood_d"][benign_va] < opt_params["lambda_ood"]).mean())
        if opt_params["lambda_ood"] < 1e8
        else 1.0
    )
    q_dtr_ref = (
        float((full_res["d_tr"][benign_va] < opt_params["delta_traffic"]).mean())
        if opt_params["delta_traffic"] < OFF
        else 1.0
    )

    def _score_fold_metrics(
        fr: dict[str, object],
        va_y_f: np.ndarray,
        unseen_mask: np.ndarray,
        *,
        is_full: bool = False,
    ) -> tuple[float, float, float, float, float]:
        if is_full:
            th_f = float(opt_params["theta"])
            lam_f = float(opt_params["lambda_ood"])
            dtr_f = float(opt_params["delta_traffic"])
        else:
            th_f = float(np.quantile(fr["p_fus"][benign_va, 0], np.clip(q_th_ref, 0.0, 1.0)))
            if req_argmax:
                th_f = min(th_f, 0.55)
            lam_f = (
                float(np.quantile(fr["ood_d"][benign_va], np.clip(q_lam_ref, 0.0, 1.0)))
                if opt_params["lambda_ood"] < 1e8
                else float("inf")
            )
            dtr_f = (
                float(np.quantile(fr["d_tr"][benign_va], np.clip(q_dtr_ref, 0.0, 1.0)))
                if opt_params["delta_traffic"] < OFF
                else OFF
            )
        d_tx, q_adj = text_disagreement(q_va_sel, fr["q_tr"], pi_str=pi_str, pi_win=pi_win)
        v, _, fam_p = decide(
            fr["p_fus"],
            q_va_sel,
            va_rules,
            th_f,
            opt_params["tau_m"],
            OFF,
            ood_distance=fr["ood_d"],
            lambda_ood=lam_f,
            d_traffic=fr["d_tr"],
            delta_traffic=dtr_f,
            d_text=d_tx if opt_params["delta_text"] < OFF else None,
            delta_text=opt_params["delta_text"],
            q_text_adj=q_adj,
            q_traffic=fr["q_tr"],
            tau_text_high=float(opt_params.get("tau_text_high", OFF)),
            tau_text_high_space=tau_tx_space,
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        leak = float((v[unseen_mask] == "normal").mean()) if unseen_mask.any() else float("nan")
        id_m = va_y_f != UNKNOWN
        sel = unseen_mask | id_m
        auroc = (
            float(roc_auc_score(unseen_mask[sel], fr["ood_d"][sel])) if unseen_mask.any() else float("nan")
        )
        fpr = float((v[benign_va] != "normal").mean())
        c1 = cost_per_1000(s1, va_y_f, v, fam_p)
        c0 = cost_per_1000(s0, va_y_f, v, fam_p)
        return leak, auroc, fpr, c1, c0

    per_fam_leak: dict[str, float] = {}
    per_fam_auroc: dict[str, float] = {}
    fprs, c1s, c0s = [], [], []

    known_va = va.y != UNKNOWN
    f1_known = float(
        sk_f1(
            va.y[known_va],
            full_res["p_fus"][known_va].argmax(1),
            average="macro",
            labels=list(range(n_cls)),
            zero_division=0,
        )
    )
    lk_i, au_i, fpr_i, c1_i, c0_i = _score_fold_metrics(full_res, va.y, val_inj_mask, is_full=True)
    per_fam_leak[cfg.data.validation_family] = lk_i
    per_fam_auroc[cfg.data.validation_family] = au_i
    fprs.append(fpr_i)
    c1s.append(c1_i)
    c0s.append(c0_i)

    for fam in cfg.data.known_families:
        fam_idx = names.index(fam)
        va_y_f = np.where(va.y == fam_idx, UNKNOWN, va.y)
        unseen_m = va.y == fam_idx
        lk, au, fpr_f, c1_f, c0_f = _score_fold_metrics(fold_results[fam], va_y_f, unseen_m)
        per_fam_leak[fam] = lk
        per_fam_auroc[fam] = au
        fprs.append(fpr_f)
        c1s.append(c1_f)
        c0s.append(c0_f)

    n_unseen_pooled = int(
        val_inj_mask.sum() + sum(int((va.y == names.index(f)).sum()) for f in cfg.data.known_families)
    )
    neural_summary = LofoSummary(
        system="TriLens Tri-Modal Decoupled Fusion (pure-neural LOFO)",
        seeds=[seed],
        known_macro_f1_mean=f1_known,
        known_macro_f1_std=0.0,
        macro_lofo_leakage_mean=float(np.mean(list(per_fam_leak.values()))),
        macro_lofo_leakage_std=0.0,
        macro_lofo_ood_auroc_mean=float(np.mean(list(per_fam_auroc.values()))),
        macro_lofo_ood_auroc_std=0.0,
        benign_false_escalation_mean=float(np.mean(fprs)),
        cost_s1_mean=float(np.mean(c1s)),
        cost_s0_mean=float(np.mean(c0s)),
        n_unseen_pooled=n_unseen_pooled,
        per_family_leakage=per_fam_leak,
        per_family_ood_auroc=per_fam_auroc,
    )

    if hgb_summary_path is not None and hgb_summary_path.is_file():
        hgb_summary = LofoSummary.model_validate_json(hgb_summary_path.read_text(encoding="utf-8"))
    else:
        hgb_summary = run_hgb_lofo_benchmark(cfg, tr, va, ledger, seeds=cfg.scratch_seeds)

    gate = evaluate_hybrid_kill_gate(neural_summary, hgb_summary)
    report = {
        "seed": seed,
        "text_calibration": bfit.model_dump(),
        "lofo_thresholds": opt_params,
        "threshold_cis": cis,
        "neural": neural_summary.model_dump(),
        "neural_lofo": neural_summary.model_dump(),
        "hgb": hgb_summary.model_dump(),
        "hgb_lofo": hgb_summary.model_dump(),
        "gate_g1": gate.model_dump(),
        "gate_g1_decision": gate.decision,
        "decision": gate.decision,
        "neural_macro_f1": round(neural_summary.known_macro_f1_mean, 4),
        "hgb_macro_f1": round(hgb_summary.known_macro_f1_mean, 4),
        "neural_leakage": round(neural_summary.macro_lofo_leakage_mean, 4),
        "hgb_leakage": round(hgb_summary.macro_lofo_leakage_mean, 4),
    }
    out_json = cfg.paths.outputs / "eval" / "lofo_gate_g1.json"
    write_json(out_json, report)
    write_json(cfg.paths.outputs / "eval" / "lofo_summary.json", report)
    return report
