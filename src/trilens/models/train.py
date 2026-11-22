"""Training loops for the from-scratch conn model and the LoRA string model.

Both log every evaluation to loguru, a CSV under outputs/training/ and TensorBoard (logs/tensorboard, offline),
save checkpoints named by epoch and validation metric, and copy the best one to checkpoints/release/ with a
pointer manifest. Both refuse to train on items missing from the 10k ledger.
"""

import csv
import math
import shutil
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from loguru import logger
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.tensorboard import SummaryWriter

from trilens.data.dataset import UNKNOWN, WindowSet, augment, classes, collate, load_windows
from trilens.data.fetch import sha256_file
from trilens.data.ledger import Ledger
from trilens.data.windows import CONTEXT, event_feature_names
from trilens.models.conn import ConnTransformer
from trilens.utils.config import Config, config_hash
from trilens.utils.provenance import ReleaseEntry, ReleaseFile, ReleaseManifest, git_sha, write_json
from trilens.utils.seed import make_repeatable


class RunLog:
    """One row per evaluation to CSV + TensorBoard + loguru."""

    def __init__(self, cfg: Config, name: str) -> None:
        """Start a fresh CSV and TensorBoard run directory for ``name``."""
        self.csv = cfg.paths.outputs / "training" / f"{name}_epochs.csv"
        self.csv.parent.mkdir(parents=True, exist_ok=True)
        self.csv.unlink(missing_ok=True)
        tb_dir = cfg.paths.logs / "tensorboard" / name
        shutil.rmtree(tb_dir, ignore_errors=True)
        self.tb = SummaryWriter(str(tb_dir))
        self.name = name

    def row(self, step: int, values: dict[str, float]) -> None:
        """Append one evaluation row."""
        new = not self.csv.exists()
        with self.csv.open("a", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(values))
            if new:
                w.writeheader()
            w.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in values.items()})
        for k, v in values.items():
            if k not in ("epoch", "step"):
                self.tb.add_scalar(f"{self.name}/{k}", v, step)
        self.tb.flush()
        logger.bind(run=self.name, **values).info("evaluation")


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
    entry = ReleaseEntry(selected_from=src.as_posix(), files=copied, validation=metric, git_sha=git_sha(),
                         config_hash=config_hash(cfg))
    write_json(manifest_path, ReleaseManifest.model_validate({**manifest.model_dump(), key: entry.model_dump()})
               .model_dump(mode="json", exclude_none=True))
    logger.bind(key=key, selected_from=src.as_posix(), files=[c.file for c in copied], validation=metric).info(
        "checkpoint released")


# ---------------------------------------------------------------- conn model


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


@torch.inference_mode()
def predict_conn(model: ConnTransformer, ws: WindowSet, batch_size: int = 64, embed: bool = False) -> np.ndarray:
    """Logits (or embeddings) for every window in ``ws`` order."""
    model.eval()
    lengths = np.array([len(e) for e in ws.events])
    order = np.argsort(lengths, kind="stable")
    out: list[np.ndarray] = [np.empty(0)] * len(ws)
    max_events = int(model.arch["max_events"])
    for i in range(0, len(order), batch_size):
        idx = order[i: i + batch_size]
        x, pad, ctx = collate([ws.events[j] for j in idx], ws.context[idx], max_events)
        res = model.embed(x, pad, ctx) if embed else model(x, pad, ctx)
        for j, r in zip(idx, res.numpy(), strict=True):
            out[j] = r
    return np.stack(out)


def train_conn(cfg: Config, epochs: int | None = None) -> Path:
    """Train the conn Transformer from random init; returns the release checkpoint path."""
    sc = cfg.scratch
    make_repeatable(cfg.seed, cfg.threads)
    names = classes(cfg)
    tr = load_windows(cfg, ("train",), purpose="train")
    Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger).require("windows", tr.meta["window_id"].to_list())
    va = load_windows(cfg, ("val",), purpose="early-stopping")
    if (tr.y == UNKNOWN).any():
        raise ValueError("train split contains windows outside the known classes")
    allev = np.concatenate(tr.events)
    model = ConnTransformer.from_config(sc, allev.shape[1], len(CONTEXT), len(names), cfg.data.max_events)
    model.set_normaliser(allev.mean(0), allev.std(0), tr.context.mean(0), tr.context.std(0))
    del allev
    counts = np.bincount(tr.y, minlength=len(names)).astype(np.float64)
    weights = (counts.sum() / (len(names) * np.maximum(counts, 1))) if sc.class_balance else np.ones(len(names))
    loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=sc.lr, weight_decay=sc.weight_decay)
    n_epochs = epochs or sc.epochs
    steps_per_epoch = math.ceil(len(tr) / sc.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=sc.lr, total_steps=n_epochs * steps_per_epoch,
                                                pct_start=sc.warmup_frac)
    rng = np.random.default_rng(cfg.seed)
    lengths = np.array([len(e) for e in tr.events])
    log = RunLog(cfg, "conn")
    ckpt_dir = cfg.paths.checkpoints / "conn"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    known = va.y != UNKNOWN
    best, best_path, stale = -1.0, None, 0
    logger.bind(train=len(tr), val=len(va), classes=names, class_counts=counts.tolist()).info("conn training start")
    for epoch in range(1, n_epochs + 1):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for idx in _batches(lengths, sc.batch_size, rng):
            ev = [augment(tr.events[i], rng, sc.crop_min, sc.event_dropout) for i in idx]
            x, pad, ctx = collate(ev, tr.context[idx], cfg.data.max_events)
            loss = loss_fn(model(x, pad, ctx), torch.from_numpy(tr.y[idx]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), sc.grad_clip)
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
            n += len(idx)
        logits = predict_conn(model, va)
        lk = torch.from_numpy(logits[known])
        val_loss = loss_fn(lk, torch.from_numpy(va.y[known])).item()
        pred = logits.argmax(1)
        f1 = f1_score(va.y[known], pred[known], average="macro", labels=list(range(len(names))), zero_division=0)
        msp = torch.softmax(torch.from_numpy(logits), 1).max(1).values.numpy()
        ood = roc_auc_score((~known).astype(int), -msp) if (~known).any() else float("nan")
        row = {"epoch": epoch, "step": epoch * steps_per_epoch, "train_loss": total / n, "val_loss": val_loss,
               "val_macro_f1": float(f1), "val_accuracy": float((pred[known] == va.y[known]).mean()),
               "val_unknown_auroc_msp": float(ood), "lr": sched.get_last_lr()[0], "seconds": time.time() - t0}
        log.row(epoch, row)
        path = ckpt_dir / f"epoch{epoch:02d}-valf1-{f1:.4f}.safetensors"
        model.save(path, {"classes": names, "features": event_feature_names(), "context": list(CONTEXT),
                          "epoch": epoch, "val_macro_f1": float(f1), "config_hash": config_hash(cfg)})
        if f1 > best:
            best, best_path, stale = f1, path, 0
        else:
            stale += 1
            if stale >= sc.patience:
                logger.bind(epoch=epoch, best=best).info("early stopping")
                break
    assert best_path is not None
    _release(cfg, "conn", best_path, [best_path, best_path.with_suffix(".json")], {"val_macro_f1": float(best)})
    return cfg.paths.checkpoints / "release" / "conn" / best_path.name


# ---------------------------------------------------------------- string model


def train_text(cfg: Config, epochs: int | None = None) -> Path:
    """Fine-tune ModernBERT-base + LoRA on the ledger's training strings; returns the release adapter dir."""
    from trilens.models.text import build_lora, load_tokenizer, score_strings  # heavy imports

    ft = cfg.finetune
    make_repeatable(cfg.seed, cfg.threads)
    sset = pl.read_parquet(cfg.paths.processed / "strings.parquet")
    tr = sset.filter(pl.col("split") == "train").sort("id")
    va = sset.filter(pl.col("split") == "val").sort("id")
    Ledger(cfg.paths.outputs / "ledger.json", cfg.ledger).require("strings", tr["id"].to_list())
    tok = load_tokenizer(ft.base_dir)
    model = build_lora(ft)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=ft.lr, weight_decay=ft.weight_decay)
    n_epochs = epochs or ft.epochs
    steps_per_epoch = math.ceil(tr.height / ft.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=ft.lr, total_steps=n_epochs * steps_per_epoch,
                                                pct_start=ft.warmup_frac)
    eval_every = max(1, steps_per_epoch // ft.evals_per_epoch)
    rng = np.random.default_rng(cfg.seed)
    texts, labels = tr["text"].to_list(), tr["label"].to_numpy()
    log = RunLog(cfg, "text")
    ckpt_dir = cfg.paths.checkpoints / "text"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    best, best_dir, stale, step = -1.0, None, 0, 0
    running, seen, t0 = 0.0, 0, time.time()
    logger.bind(train=tr.height, val=va.height, trainable=sum(p.numel() for p in params)).info("text training start")
    for epoch in range(1, n_epochs + 1):
        perm = rng.permutation(tr.height)
        for b in range(steps_per_epoch):
            idx = perm[b * ft.batch_size: (b + 1) * ft.batch_size]
            model.train()
            enc = tok([texts[i] for i in idx], truncation=True, max_length=ft.max_length, padding=True,
                      return_tensors="pt")
            loss = torch.nn.functional.cross_entropy(model(**enc).logits, torch.from_numpy(labels[idx]).long())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, ft.grad_clip)
            opt.step()
            sched.step()
            step += 1
            running += loss.item() * len(idx)
            seen += len(idx)
            if step % eval_every and b != steps_per_epoch - 1:
                continue
            p = np.array(score_strings(model, tok, va["text"].to_list(), ft.max_length))
            y = va["label"].to_numpy()
            auroc = float(roc_auc_score(y, p))
            val_loss = float(-np.mean(y * np.log(np.clip(p, 1e-7, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-7, 1))))
            row = {"epoch": round(step / steps_per_epoch, 3), "step": step, "train_loss": running / seen,
                   "val_loss": val_loss, "val_auroc": auroc, "val_f1": float(f1_score(y, p >= 0.5)),
                   "lr": sched.get_last_lr()[0], "seconds": time.time() - t0}
            log.row(step, row)
            running, seen, t0 = 0.0, 0, time.time()
            out = ckpt_dir / f"epoch{epoch:02d}-step{step:04d}-valauroc-{auroc:.4f}"
            model.save_pretrained(str(out))
            if auroc > best:
                best, best_dir, stale = auroc, out, 0
            else:
                stale += 1
        if stale >= ft.patience * ft.evals_per_epoch:
            logger.bind(epoch=epoch, best=best).info("early stopping")
            break
    assert best_dir is not None
    _release(cfg, "text", best_dir, sorted(f for f in best_dir.iterdir() if f.suffix in (".json", ".safetensors")),
             {"val_auroc": best})
    return cfg.paths.checkpoints / "release" / "text"
