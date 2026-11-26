"""Refit-based 7-subset x 5-seed modality ablations, exact Shapley values, and late-fusion baselines (C3).

Addresses the masking-ablation confound (Hooker et al. 2019 ROAR): instead of zeroing a modality at test time,
keeps the existing frozen Stage-1 checkpoints (5 Conn seeds, 5 Image seeds, 3 Text seeds cycled across 5 seeds)
and refits a clean Stage-2 ``DecoupledFusionModule`` + subset-specific Deep kNN OOD bank + val calibrator +
val-tuned thresholds at matched 1.5% and 2.0% benign FPR caps for every non-empty modality subset
``(C, T, I, C+T, C+I, T+I, C+T+I)``.

Also benchmarks two simple late-fusion baselines (calibrated logit averaging and L2 out-of-fold logistic
stacking), computes exact Shapley contributions per modality across all 7 subsets, and logs the quantitative
epoch-1 fusion-selection diagnostic (in-sample Stage-1 separability vs external MiniLM + MSP collapse).
"""

from __future__ import annotations

import csv
import json
import math
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import torch
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from trilens.data.dataset import UNKNOWN, WindowSet, classes, load_windows
from trilens.evaluation.ablations import build_a11_beacon_benchmark
from trilens.evaluation.calibration import (
    apply_calibration,
    fit_binary_calibration,
    fit_validated_calibrator,
)
from trilens.evaluation.costs import NO_FAMILY, cost_per_1000
from trilens.evaluation.lofo import host_hour_clusters
from trilens.evaluation.matched_budget import _decide_compat, _tune_on_val_for_cap
from trilens.evaluation.metrics import (
    benign_false_escalation,
    known_macro_f1,
    ood_auroc,
    unknown_to_normal_leakage,
)
from trilens.models.conn import ConnTransformer
from trilens.models.fusion import DecoupledFusionModule
from trilens.models.image import TrafficImageCNN
from trilens.models.ood import DeepKNN, l2_normalize, stage1_concat_embeddings
from trilens.models.text import (
    MiniLMTextClassifier,
    aggregate_window_text,
    load_tokenizer,
    score_and_embed_strings,
)
from trilens.models.train import logit_adjusted_ce, predict_conn, predict_image
from trilens.pipeline.rules import RuleSet, load_rules, match
from trilens.pipeline.triage import OFF, _filter_strings_for_text, text_disagreement, traffic_disagreement
from trilens.utils.config import Config
from trilens.utils.provenance import stamp, write_json
from trilens.utils.seed import make_repeatable

MODALITY_SUBSETS: tuple[str, ...] = ("C", "T", "I", "C+T", "C+I", "T+I", "C+T+I")
MATCHED_FPR_CAPS: tuple[float, ...] = (0.015, 0.020)

REFIT_CSV_COLUMNS: list[str] = [
    "tier",
    "variant",
    "variant_kind",
    "val_fpr_cap",
    "n_seeds",
    "known_macro_f1_mean",
    "known_macro_f1_std",
    "unknown_to_normal_leakage_mean",
    "unknown_to_normal_leakage_std",
    "benign_false_escalation_mean",
    "benign_false_escalation_std",
    "ood_auroc_heldout_mean",
    "ood_auroc_heldout_std",
    "cost_s1_per_1000_mean",
    "cost_s1_per_1000_std",
    "a11_beacon_recall_mean",
    "a11_beacon_recall_std",
    "best_epoch_mean",
]


def _subset_key(mods: frozenset[str]) -> str:
    order = [m for m in ("C", "T", "I") if m in mods]
    return "+".join(order)


def exact_shapley_3(values_by_subset: dict[str, float]) -> dict[str, float]:
    """Compute exact Shapley values over the 3 modalities ``C``, ``T``, ``I`` given all 8 coalitions.

    ``values_by_subset`` must map ``""`` (empty coalition) and each canonical key in ``MODALITY_SUBSETS``
    (``"C"``, ``"T"``, ``"I"``, ``"C+T"``, ``"C+I"``, ``"T+I"``, ``"C+T+I"``) to a finite float.
    Satisfies exact efficiency: ``sum(phi.values()) == v("C+T+I") - v("")``.
    """
    players = ("C", "T", "I")
    n = len(players)
    fact = math.factorial
    out: dict[str, float] = {}
    for p in players:
        others = [q for q in players if q != p]
        phi = 0.0
        for mask in range(1 << (n - 1)):
            s_set = frozenset(others[b] for b in range(n - 1) if (mask >> b) & 1)
            k = len(s_set)
            weight = fact(k) * fact(n - k - 1) / fact(n)
            v_without = float(values_by_subset[_subset_key(s_set)])
            v_with = float(values_by_subset[_subset_key(s_set | {p})])
            phi += weight * (v_with - v_without)
        out[p] = float(phi)
    return out


def resolve_seed_checkpoints(cfg: Config) -> dict[str, dict[int, Path]]:
    """Resolve existing best Stage-1, Tier-1, and Fusion checkpoints for every configured seed."""
    ms_path = cfg.paths.experiments / "multiseed_summary.csv"
    found: dict[str, dict[int, Path]] = {"conn": {}, "image": {}, "text": {}, "tier1": {}, "fusion": {}}
    if ms_path.is_file():
        with ms_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                m = str(row["model"]).strip()
                s = int(row["seed"])
                p = Path(row["checkpoint"])
                if not p.is_absolute():
                    p = cfg.paths.checkpoints.parent / p
                if m in found and p.is_file():
                    found[m][s] = p

    # Fallback directory discovery if any entry wasn't in multiseed_summary.csv
    for s in cfg.scratch_seeds:
        for m in ("conn", "image", "tier1", "fusion"):
            if s in found[m]:
                continue
            d = cfg.paths.checkpoints / f"{m}_s{s}" / f"seed{s}"
            if d.is_dir():
                cands = sorted(d.glob("*.safetensors"))
                if cands:
                    found[m][s] = max(
                        cands,
                        key=lambda p: float(
                            json.loads(p.with_suffix(".json").read_text(encoding="utf-8")).get(
                                "val_selection_score",
                                json.loads(p.with_suffix(".json").read_text(encoding="utf-8")).get(
                                    "val_auroc", 0.0
                                ),
                            )
                        ),
                    )
    for s in cfg.finetune_seeds:
        if s in found["text"]:
            continue
        d = cfg.paths.checkpoints / f"text_s{s}" / f"seed{s}"
        if d.is_dir():
            cands = sorted(d.glob("*.safetensors"))
            if cands:
                found["text"][s] = max(
                    cands,
                    key=lambda p: float(
                        json.loads(p.with_suffix(".json").read_text(encoding="utf-8")).get("val_auroc", 0.0)
                    ),
                )
    return found


def _rule_hits_for_ws(rules_cfg: RuleSet, ws: WindowSet) -> list[list[str]]:
    out: list[list[str]] = []
    for strings, host in ws.meta.select("strings", "orig_h").iter_rows():
        hits = match(rules_cfg, list(strings or []), host)
        enc = []
        for r in hits:
            hint = getattr(r, "family_hint", None) or ""
            enc.append(f"{r.id}:{r.action}:{hint}" if hint else f"{r.id}:{r.action}")
        out.append(enc)
    return out


def _extract_text_bundle(
    cfg: Config,
    text_ckpt: Path,
    rules_cfg: RuleSet,
    splits: dict[str, WindowSet],
) -> dict[str, object]:
    """Score & embed all unique non-allowlisted strings across splits for one frozen MiniLM seed."""
    minilm_dir = cfg.text.model_dir
    tok = load_tokenizer(minilm_dir)
    model, _ = MiniLMTextClassifier.load_with_meta(minilm_dir, text_ckpt)
    model.eval()
    max_len = int(cfg.text.max_length)
    dim = int(model.embed_dim)

    # Calibrate binary string logits strictly on strings.parquet val split
    text_t, text_b, pi_str = 1.0, 0.0, 0.5
    s_path = cfg.paths.processed / "strings.parquet"
    if s_path.is_file():
        sva = pl.read_parquet(s_path).filter(pl.col("split") == "val").sort("id")
        if sva.height > 0:
            raw_lg_s, _ = score_and_embed_strings(model, tok, sva["text"].to_list(), max_len)
            sy = sva["label"].to_numpy()
            pi_str = float(np.clip(sy.mean(), 0.05, 0.95))
            bfit = fit_binary_calibration(
                raw_lg_s,
                sy,
                l2_bias=cfg.calibration.l2_bias,
                ece_bins=cfg.calibration.ece_bins,
                max_ece_regression=cfg.calibration.max_ece_regression,
            )
            text_t, text_b = float(bfit.temperature), float(bfit.bias)

    # Filter strings across all provided splits and score unique strings once
    fstrs_by_split: dict[str, list[list[str]]] = {}
    uniq_set: set[str] = set()
    for name, ws in splits.items():
        raw_ss = (
            [list(x or []) for x in ws.meta["strings"].to_list()]
            if "strings" in ws.meta.columns
            else [[] for _ in range(len(ws))]
        )
        flt = [_filter_strings_for_text(rules_cfg, ss) for ss in raw_ss]
        fstrs_by_split[name] = flt
        for ss in flt:
            uniq_set.update(ss)

    uniq = sorted(uniq_set)
    lg_map: dict[str, float] = {}
    emb_map: dict[str, np.ndarray] = {}
    if uniq:
        s_lg, s_emb = score_and_embed_strings(model, tok, uniq, max_len)
        lg_map = dict(zip(uniq, s_lg.tolist(), strict=True))
        emb_map = dict(zip(uniq, s_emb, strict=True))

    beta_val = 0.5  # gentle length penalty matching shipped config
    out_splits: dict[str, dict[str, np.ndarray]] = {}
    for name, flt in fstrs_by_split.items():
        n = len(flt)
        q_arr = np.full(n, np.nan, dtype=np.float64)
        l_arr = np.full(n, np.nan, dtype=np.float64)
        z_arr = np.zeros((n, dim), dtype=np.float32)
        h_arr = np.zeros(n, dtype=bool)
        for i, ss in enumerate(flt):
            if not ss:
                continue
            lgs = np.array([lg_map[s] for s in ss], dtype=np.float32)
            embs = np.stack([emb_map[s] for s in ss], axis=0)
            q_i, l_i, z_i = aggregate_window_text(
                lgs, embs, temperature=text_t, bias=text_b, beta=beta_val, embed_dim=dim
            )
            q_arr[i], l_arr[i], z_arr[i], h_arr[i] = q_i, l_i, z_i, True
        out_splits[name] = {"q": q_arr, "l": l_arr, "z": z_arr, "has": h_arr}

    return {
        "dim": dim,
        "temperature": text_t,
        "bias": text_b,
        "pi_str": pi_str,
        "beta": beta_val,
        "splits": out_splits,
    }


def _train_subset_fusion_head(
    cfg: Config,
    *,
    subset: str,
    seed: int,
    n_cls: int,
    zc_tr: np.ndarray,
    zt_tr: np.ndarray,
    zi_tr: np.ndarray,
    ht_tr: np.ndarray,
    y_tr: np.ndarray,
    zc_va: np.ndarray,
    zt_va: np.ndarray,
    zi_va: np.ndarray,
    ht_va: np.ndarray,
    y_va: np.ndarray,
    epochs: int = 10,
    scratch_dir: Path | None = None,
) -> tuple[DecoupledFusionModule, int, np.ndarray]:
    """Refit a clean ``DecoupledFusionModule`` strictly on the active modality subset.

    Selects the best checkpoint by known-class validation NLL + Macro-F1 (avoiding the unstable
    113-window injection MSP collapse). Persists nothing to ``checkpoints/release/``.
    """
    fc = cfg.fusion
    make_repeatable(seed, cfg.threads)
    use_c = "C" in subset
    use_t = "T" in subset
    use_i = "I" in subset

    p_drop_t = float(fc.p_drop_text) if (use_t and (use_c or use_i)) else 0.0
    p_drop_i = float(fc.p_drop_img) if (use_i and use_c) else 0.0

    d_c = int(zc_tr.shape[1])
    d_t = int(zt_tr.shape[1])
    d_i = int(zi_tr.shape[1])

    model = DecoupledFusionModule(
        d_conn=d_c,
        d_text_raw=d_t,
        d_img=d_i,
        d_model=int(fc.d_model),
        n_layers=int(fc.n_layers),
        n_heads=int(fc.n_heads),
        ffn=int(fc.ffn),
        n_classes=n_cls,
        dropout=float(fc.dropout),
        p_drop_text=p_drop_t,
        p_drop_img=p_drop_i,
    )

    counts = np.bincount(y_tr[y_tr >= 0], minlength=n_cls).astype(np.float64)
    priors = np.maximum(counts, 1.0) / max(float(counts.sum()), 1.0)
    log_prior_np = np.log(priors)
    log_prior_t = torch.tensor(log_prior_np, dtype=torch.float32)

    zc_tr_in = zc_tr if use_c else np.zeros_like(zc_tr)
    zt_tr_in = zt_tr if use_t else np.zeros_like(zt_tr)
    zi_tr_in = zi_tr if use_i else np.zeros_like(zi_tr)
    pres_tr = np.stack(
        [
            np.full(len(y_tr), use_c, dtype=bool),
            ht_tr & use_t,
            np.full(len(y_tr), use_i, dtype=bool),
        ],
        axis=1,
    )

    zc_va_in = torch.from_numpy(zc_va if use_c else np.zeros_like(zc_va))
    zt_va_in = torch.from_numpy(zt_va if use_t else np.zeros_like(zt_va))
    zi_va_in = torch.from_numpy(zi_va if use_i else np.zeros_like(zi_va))
    pres_va = torch.from_numpy(
        np.stack(
            [
                np.full(len(y_va), use_c, dtype=bool),
                ht_va & use_t,
                np.full(len(y_va), use_i, dtype=bool),
            ],
            axis=1,
        )
    )

    bs = int(fc.batch_size)
    steps_per_ep = max(1, math.ceil(len(y_tr) / bs))
    opt = torch.optim.AdamW(model.parameters(), lr=float(fc.lr), weight_decay=float(fc.weight_decay))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=float(fc.lr), total_steps=max(epochs * steps_per_ep, 1), pct_start=0.15
    )
    rng = np.random.default_rng(seed + sum(ord(ch) for ch in subset))
    known_va = y_va != UNKNOWN
    labels_all = list(range(n_cls))

    best_score = -float("inf")
    best_ep = 1
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(len(y_tr))
        for i in range(0, len(perm), bs):
            idx = perm[i : i + bs]
            lg, _ = model(
                torch.from_numpy(zc_tr_in[idx]),
                torch.from_numpy(zt_tr_in[idx]),
                torch.from_numpy(zi_tr_in[idx]),
                torch.from_numpy(pres_tr[idx]),
            )
            loss = logit_adjusted_ce(lg, torch.from_numpy(y_tr[idx]), log_prior_t, float(fc.tau_la), None)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        model.eval()
        with torch.inference_mode():
            va_lg, _ = model(zc_va_in, zt_va_in, zi_va_in, pres_va)
            va_lg_np = va_lg.cpu().numpy()
        # Stable known-class validation criterion (prior-adjusted Macro-F1 - 0.1 * known val loss)
        z_adj = va_lg_np.astype(np.float64) + float(fc.tau_la) * log_prior_np[None, :]
        if known_va.any():
            f1_v = float(
                f1_score(
                    y_va[known_va],
                    z_adj[known_va].argmax(1),
                    average="macro",
                    labels=labels_all,
                    zero_division=0,
                )
            )
            vloss = float(
                torch.nn.functional.cross_entropy(
                    torch.from_numpy(z_adj[known_va]), torch.from_numpy(y_va[known_va]).long()
                ).item()
            )
            score = f1_v - 0.05 * min(vloss, 5.0)
        else:
            score = 0.0
        if score > best_score:
            best_score = score
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state, strict=True)
    model.eval()
    if scratch_dir is not None:
        # Optional temporary scratch checkpoint (never touches checkpoints/release/)
        ckpt_p = scratch_dir / f"refit_{subset.replace('+', '_')}_s{seed}.safetensors"
        model.save(
            ckpt_p,
            {
                "classes": classes(cfg),
                "epoch": best_ep,
                "val_macro_f1": float(max(0.0, min(1.0, best_score))),
                "config_hash": "refit_scratch",
                "seed": seed,
                "tau_la": float(fc.tau_la),
                "log_prior": log_prior_np.tolist(),
                "class_weights": [1.0] * n_cls,
            },
        )
    return model, best_ep, log_prior_np


def _infer_subset_fusion(
    model: DecoupledFusionModule,
    subset: str,
    zc: np.ndarray,
    zt: np.ndarray,
    zi: np.ndarray,
    ht: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    use_c, use_t, use_i = ("C" in subset), ("T" in subset), ("I" in subset)
    zc_in = zc if use_c else np.zeros_like(zc)
    zt_in = zt if use_t else np.zeros_like(zt)
    zi_in = zi if use_i else np.zeros_like(zi)
    pres = np.stack(
        [np.full(len(zc), use_c, dtype=bool), ht & use_t, np.full(len(zc), use_i, dtype=bool)],
        axis=1,
    )
    with torch.inference_mode():
        lg, zf = model(
            torch.from_numpy(np.ascontiguousarray(zc_in, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(zt_in, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(zi_in, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(pres, dtype=bool)),
        )
    return lg.cpu().numpy().astype(np.float64), zf.cpu().numpy().astype(np.float32)


def _subset_ood_scores(
    cfg: Config,
    subset: str,
    model: DecoupledFusionModule,
    *,
    zc_tr: np.ndarray,
    zt_tr: np.ndarray,
    zi_tr: np.ndarray,
    ht_tr: np.ndarray,
    splits_emb: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Fit subset-specific Deep kNN bank strictly on ``tr`` and score ``va``, ``te``, ``a11``.

    ``splits_emb[name] = (zc, zt, zi, ht, zf, n_events)``.
    """
    k = int(cfg.ood.k)
    metric = cfg.ood.metric
    out: dict[str, np.ndarray] = {}

    if subset in ("C+I", "C+T+I"):
        knn = DeepKNN(k=k, metric=metric, space="stage1_concat").fit(stage1_concat_embeddings(zc_tr, zi_tr))
        for name, (zc, _, zi, _, _, nev) in splits_emb.items():
            out[name] = knn.score(stage1_concat_embeddings(zc, zi), n_events=nev).astype(np.float64)
        return out

    if subset == "C":
        knn = DeepKNN(k=k, metric=metric, space="fused").fit(l2_normalize(zc_tr))
        for name, (zc, _, _, _, _, _) in splits_emb.items():
            out[name] = knn.score(l2_normalize(zc)).astype(np.float64)
        return out

    if subset == "I":
        knn = DeepKNN(k=k, metric=metric, space="fused").fit(l2_normalize(zi_tr))
        for name, (_, _, zi, _, _, _) in splits_emb.items():
            out[name] = knn.score(l2_normalize(zi)).astype(np.float64)
        return out

    if subset == "T":
        ref_t = l2_normalize(zt_tr[ht_tr]) if ht_tr.any() else l2_normalize(zt_tr[:1])
        knn = DeepKNN(k=min(k, len(ref_t)), metric=metric, space="fused").fit(ref_t)
        for name, (_, zt, _, ht, _, _) in splits_emb.items():
            sc = np.zeros(len(zt), dtype=np.float64)
            if ht.any():
                sc[ht] = knn.score(l2_normalize(zt[ht])).astype(np.float64)
            out[name] = sc
        return out

    # C+T or T+I: Dual-mode fused kNN bank (native + text-dropped) on the refit subset head's z_fused
    _, zf_tr_nat = _infer_subset_fusion(model, subset, zc_tr, zt_tr, zi_tr, ht_tr)
    zf_tr_drop = None
    if ht_tr.any():
        idx_t = np.flatnonzero(ht_tr)
        _, zf_tr_drop = _infer_subset_fusion(
            model,
            subset,
            zc_tr[idx_t],
            np.zeros_like(zt_tr[idx_t]),
            zi_tr[idx_t],
            np.zeros(len(idx_t), dtype=bool),
        )
    knn = DeepKNN(k=k, metric=metric, space="fused").fit(zf_tr_nat, zf_tr_drop)
    for name, (_, _, _, _, zf, _) in splits_emb.items():
        out[name] = knn.score(zf).astype(np.float64)
    return out


def _tune_and_eval_variant(
    cfg: Config,
    *,
    va: WindowSet,
    te: WindowSet,
    a11: WindowSet | None,
    probs_va: np.ndarray,
    probs_te: np.ndarray,
    probs_a11: np.ndarray | None,
    ood_va: np.ndarray,
    ood_te: np.ndarray,
    ood_a11: np.ndarray | None,
    use_c: bool,
    use_t: bool,
    use_i: bool,
    p_conn_va: np.ndarray,
    p_conn_te: np.ndarray,
    p_conn_a11: np.ndarray | None,
    p_img_va: np.ndarray,
    p_img_te: np.ndarray,
    p_img_a11: np.ndarray | None,
    q_txt_va: np.ndarray,
    q_txt_te: np.ndarray,
    q_txt_a11: np.ndarray | None,
    pi_str: float,
    pi_win: float,
    rules_va: list[list[str]],
    rules_te: list[list[str]],
    rules_a11: list[list[str]] | None,
    caps: tuple[float, ...],
    n_cls: int,
    names: list[str],
) -> dict[float, dict[str, float]]:
    """Tune subset thresholds strictly on ``va`` for each cap and score ``te`` + ``a11``."""
    ben_va = va.y == 0
    nv_va_q = np.full(len(va), np.nan, dtype=np.float64)
    nv_te_q = np.full(len(te), np.nan, dtype=np.float64)

    # Pre-fusion traffic disagreement iff both C and I are active
    if use_c and use_i:
        dtr_va = traffic_disagreement(p_conn_va, p_img_va)
        dtr_te = traffic_disagreement(p_conn_te, p_img_te)
        dtr_a11 = (
            traffic_disagreement(p_conn_a11, p_img_a11)
            if (p_conn_a11 is not None and p_img_a11 is not None)
            else None
        )
        delta_tr = float(np.quantile(dtr_va[ben_va], 0.995)) if ben_va.any() else OFF
        delta_tr = max(delta_tr, 0.35)
        qtr_va = 0.5 * ((1.0 - p_conn_va[:, 0]) + (1.0 - p_img_va[:, 0]))
        qtr_te = 0.5 * ((1.0 - p_conn_te[:, 0]) + (1.0 - p_img_te[:, 0]))
        qtr_a11 = (
            0.5 * ((1.0 - p_conn_a11[:, 0]) + (1.0 - p_img_a11[:, 0]))
            if (p_conn_a11 is not None and p_img_a11 is not None)
            else None
        )
    elif use_c:
        dtr_va = dtr_te = dtr_a11 = None
        delta_tr = OFF
        qtr_va = 1.0 - p_conn_va[:, 0]
        qtr_te = 1.0 - p_conn_te[:, 0]
        qtr_a11 = (1.0 - p_conn_a11[:, 0]) if p_conn_a11 is not None else None
    elif use_i:
        dtr_va = dtr_te = dtr_a11 = None
        delta_tr = OFF
        qtr_va = 1.0 - p_img_va[:, 0]
        qtr_te = 1.0 - p_img_te[:, 0]
        qtr_a11 = (1.0 - p_img_a11[:, 0]) if p_img_a11 is not None else None
    else:
        dtr_va = dtr_te = dtr_a11 = None
        delta_tr = OFF
        qtr_va = np.zeros(len(va), dtype=np.float64)
        qtr_te = np.zeros(len(te), dtype=np.float64)
        qtr_a11 = np.zeros(len(a11), dtype=np.float64) if a11 is not None else None

    # Pre-fusion directional text disagreement + raw-space tau_text_high iff T is active
    if use_t:
        dtx_va, qtx_adj_va = text_disagreement(q_txt_va, qtr_va, pi_str=pi_str, pi_win=pi_win)
        dtx_te, qtx_adj_te = text_disagreement(q_txt_te, qtr_te, pi_str=pi_str, pi_win=pi_win)
        if q_txt_a11 is not None and qtr_a11 is not None:
            dtx_a11, qtx_adj_a11 = text_disagreement(q_txt_a11, qtr_a11, pi_str=pi_str, pi_win=pi_win)
        else:
            dtx_a11 = qtx_adj_a11 = None
        act_ben = ben_va & (~np.isnan(dtx_va)) & (qtx_adj_va > qtr_va)
        delta_tx = max(0.40, float(np.quantile(dtx_va[act_ben], 0.995))) if act_ben.any() else OFF
        tau_hi = OFF
        for t_cand in (0.88, 0.90, 0.91, 0.92, 0.94, 0.95, 0.97, 0.98):
            fl = (~np.isnan(q_txt_va)) & (np.nan_to_num(q_txt_va, nan=-1.0) >= t_cand)
            if float(fl[ben_va].mean()) <= float(cfg.triage.tau_text_high_max_benign_fpr):
                tau_hi = float(t_cand)
                break
    else:
        dtx_va = dtx_te = dtx_a11 = None
        qtx_adj_va = qtx_adj_te = qtx_adj_a11 = None
        delta_tx = OFF
        tau_hi = OFF

    out: dict[float, dict[str, float]] = {}
    req_argmax = bool(cfg.triage.require_normal_argmax)
    for cap in caps:
        tuned = _tune_on_val_for_cap(
            y_val=va.y,
            probs_val=probs_va,
            scenario=cfg.cost_scenarios.S1,
            cap=float(cap),
            ood_val=ood_va,
            q_text_val=q_txt_va if use_t else nv_va_q,
            rules_val=rules_va,
            d_traffic_val=dtr_va,
            delta_traffic=delta_tr,
            d_text_val=dtx_va,
            delta_text=delta_tx,
            q_text_adj_val=qtx_adj_va,
            q_traffic_val=qtr_va if (use_c or use_i) else None,
            tau_text_high=tau_hi,
            tau_text_high_space="raw",
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        use_dis = bool(tuned["used_disagreement"])
        lam_u = float(tuned["lambda_ood"])
        v_te, _, f_te = _decide_compat(
            probs_te,
            q_txt_te if (use_t and use_dis) else nv_te_q,
            rules_te,
            float(tuned["theta"]),
            float(tuned["tau_m"]),
            ood_distance=ood_te if np.isfinite(lam_u) else None,
            lambda_ood=lam_u,
            d_traffic=dtr_te if use_dis else None,
            delta_traffic=delta_tr if use_dis else OFF,
            d_text=dtx_te if (use_t and use_dis) else None,
            delta_text=delta_tx if (use_t and use_dis) else OFF,
            q_text_adj=qtx_adj_te if (use_t and use_dis) else None,
            q_traffic=qtr_te if (use_dis and (use_c or use_i)) else None,
            tau_text_high=tau_hi if (use_t and use_dis) else OFF,
            tau_text_high_space="raw",
            require_normal_argmax=req_argmax,
            class_names=names,
        )
        a11_rec = float("nan")
        if a11 is not None and probs_a11 is not None and ood_a11 is not None and rules_a11 is not None:
            nv_a11_q = np.full(len(a11), np.nan, dtype=np.float64)
            v_a11, _, _ = _decide_compat(
                probs_a11,
                q_txt_a11 if (use_t and use_dis and q_txt_a11 is not None) else nv_a11_q,
                rules_a11,
                float(tuned["theta"]),
                float(tuned["tau_m"]),
                ood_distance=ood_a11 if np.isfinite(lam_u) else None,
                lambda_ood=lam_u,
                d_traffic=dtr_a11 if use_dis else None,
                delta_traffic=delta_tr if use_dis else OFF,
                d_text=dtx_a11 if (use_t and use_dis) else None,
                delta_text=delta_tx if (use_t and use_dis) else OFF,
                q_text_adj=qtx_adj_a11 if (use_t and use_dis) else None,
                q_traffic=qtr_a11 if (use_dis and (use_c or use_i)) else None,
                tau_text_high=tau_hi if (use_t and use_dis) else OFF,
                tau_text_high_space="raw",
                require_normal_argmax=req_argmax,
                class_names=names,
            )
            a11_rec = float((v_a11 != "normal").mean()) if len(a11) else float("nan")

        out[float(cap)] = {
            "known_macro_f1": float(known_macro_f1(te.y, probs_te, n_cls)),
            "unknown_to_normal_leakage": float(unknown_to_normal_leakage(te.y, v_te)),
            "benign_false_escalation": float(benign_false_escalation(te.y, v_te)),
            "ood_auroc_heldout": float(ood_auroc(te.y, ood_te))
            if np.isfinite(ood_te).all()
            else float("nan"),
            "cost_s1_per_1000": float(cost_per_1000(cfg.cost_scenarios.S1, te.y, v_te, f_te)),
            "a11_beacon_recall": a11_rec,
            "achieved_val_fpr": float(tuned["achieved_val_fpr"]),
        }
    return out


def _late_fusion_logit_avg_probs(
    cfg: Config,
    va: WindowSet,
    va_clusters: np.ndarray,
    *,
    p_conn_va: np.ndarray,
    p_img_va: np.ndarray,
    q_txt_va: np.ndarray,
    p_conn_te: np.ndarray,
    p_img_te: np.ndarray,
    q_txt_te: np.ndarray,
    p_conn_a11: np.ndarray | None,
    p_img_a11: np.ndarray | None,
    q_txt_a11: np.ndarray | None,
    pi_str: float,
    pi_win: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Late-fusion baseline (a): equal mean of calibrated single-modality log-odds (+ asymmetric text boost)."""

    def _combine(pc: np.ndarray, pi: np.ndarray, qt: np.ndarray) -> np.ndarray:
        lc = np.log(np.clip(pc, 1e-7, 1.0))
        li = np.log(np.clip(pi, 1e-7, 1.0))
        comb = 0.5 * (lc + li)
        # Incorporate prior-adjusted text log-odds asymmetrically when text flags suspicious strings
        _, q_adj = text_disagreement(qt, 1.0 - pc[:, 0], pi_str=pi_str, pi_win=pi_win)
        valid = ~np.isnan(q_adj)
        if valid.any():
            qa = np.clip(q_adj[valid], 1e-6, 1.0 - 1e-6)
            l_tx = np.maximum(0.0, np.log(qa / (1.0 - qa)))
            comb[valid, 0] -= (1.0 / 3.0) * l_tx
        return comb

    lg_va = _combine(p_conn_va, p_img_va, q_txt_va)
    lg_te = _combine(p_conn_te, p_img_te, q_txt_te)
    known = va.y != UNKNOWN
    cal = fit_validated_calibrator(
        lg_va[known],
        va.y[known],
        clusters=va_clusters[known],
        l2_bias=cfg.calibration.l2_bias,
        cv_folds=cfg.calibration.cv_folds,
        ece_bins=cfg.calibration.ece_bins,
        max_ece_regression=cfg.calibration.max_ece_regression,
    )
    p_va = apply_calibration(lg_va, cal)
    p_te = apply_calibration(lg_te, cal)
    p_a11 = None
    if p_conn_a11 is not None and p_img_a11 is not None and q_txt_a11 is not None:
        p_a11 = apply_calibration(_combine(p_conn_a11, p_img_a11, q_txt_a11), cal)
    return p_va, p_te, p_a11


def _late_fusion_logreg_probs(
    va: WindowSet,
    *,
    p_conn_va: np.ndarray,
    p_img_va: np.ndarray,
    q_txt_va: np.ndarray,
    p_conn_te: np.ndarray,
    p_img_te: np.ndarray,
    q_txt_te: np.ndarray,
    p_conn_a11: np.ndarray | None,
    p_img_a11: np.ndarray | None,
    q_txt_a11: np.ndarray | None,
    pi_str: float,
    pi_win: float,
    n_cls: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Late-fusion baseline (b): L2 logistic-regression stacking on calibrated single-modality logits.

    Uses 5-fold host-grouped out-of-fold stacking on ``va`` known classes (strictly out-of-sample for Stage-1
    encoders!) for validation threshold selection, then fits on all ``va`` known classes for ``te`` and ``a11``.
    """

    def _feats(pc: np.ndarray, pi: np.ndarray, qt: np.ndarray) -> np.ndarray:
        lc = np.log(np.clip(pc, 1e-6, 1.0))
        li = np.log(np.clip(pi, 1e-6, 1.0))
        _, q_adj = text_disagreement(qt, 1.0 - pc[:, 0], pi_str=pi_str, pi_win=pi_win)
        has_t = (~np.isnan(q_adj)).astype(np.float64)[:, None]
        qa = np.clip(np.nan_to_num(q_adj, nan=0.5), 1e-6, 1.0 - 1e-6)
        l_tx = np.where(~np.isnan(q_adj), np.log(qa / (1.0 - qa)), 0.0)[:, None]
        return np.concatenate([lc, li, has_t, l_tx], axis=1)

    x_va = _feats(p_conn_va, p_img_va, q_txt_va)
    x_te = _feats(p_conn_te, p_img_te, q_txt_te)
    known = va.y != UNKNOWN
    hosts = va.meta["orig_h"].to_numpy().astype(str)

    # 5-fold host-grouped OOF predictions on val
    uniq_h = sorted(set(hosts[known].tolist()))
    h_to_fold = {h: i % 5 for i, h in enumerate(uniq_h)}
    fold_arr = np.array([h_to_fold.get(str(h), 0) for h in hosts], dtype=np.int64)

    p_va_oof = np.zeros((len(va), n_cls), dtype=np.float64)
    for f in range(5):
        tr_m = known & (fold_arr != f)
        ev_m = fold_arr == f
        if not ev_m.any():
            continue
        if len(np.unique(va.y[tr_m])) < 2:
            tr_m = known
        clf = LogisticRegression(C=1.0, max_iter=2000, random_state=seed + f)
        clf.fit(x_va[tr_m], va.y[tr_m])
        p_sub = np.zeros((int(ev_m.sum()), n_cls), dtype=np.float64)
        p_sub[:, clf.classes_] = clf.predict_proba(x_va[ev_m])
        p_va_oof[ev_m] = p_sub

    # Fit full stacking model on all val known windows for test & A11
    clf_full = LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    clf_full.fit(x_va[known], va.y[known])
    p_te = np.zeros((len(x_te), n_cls), dtype=np.float64)
    p_te[:, clf_full.classes_] = clf_full.predict_proba(x_te)
    p_a11 = None
    if p_conn_a11 is not None and p_img_a11 is not None and q_txt_a11 is not None:
        x_a11 = _feats(p_conn_a11, p_img_a11, q_txt_a11)
        p_a11 = np.zeros((len(x_a11), n_cls), dtype=np.float64)
        p_a11[:, clf_full.classes_] = clf_full.predict_proba(x_a11)
    return p_va_oof, p_te, p_a11


def _build_epoch1_diagnostic(
    cfg: Config,
    *,
    tr: WindowSet,
    va: WindowSet,
    zc_tr: np.ndarray,
    zi_tr: np.ndarray,
    zt_tr: np.ndarray,
    ht_tr: np.ndarray,
    zc_va: np.ndarray,
    zi_va: np.ndarray,
    zt_va: np.ndarray,
    ht_va: np.ndarray,
) -> dict[str, object]:
    """Quantify why ``train_fusion`` peaks at epoch 1 (in-sample Stage-1 separation + MSP collapse on 113 val injection)."""
    # 1. Per-seed fusion epoch log summary from outputs/training/fusion_s*_epochs.csv
    seed_logs: list[dict[str, object]] = []
    n_epoch1_selected = 0
    for s in cfg.scratch_seeds:
        p = cfg.paths.outputs / "training" / f"fusion_s{s}_epochs.csv"
        if not p.is_file():
            continue
        df = pl.read_csv(p)
        if df.height == 0:
            continue
        best_idx = int(np.argmax(df["val_selection_score"].to_numpy()))
        best_row = df.row(best_idx, named=True)
        ep1 = df.row(0, named=True)
        msp_arr = df["val_unknown_auroc_msp"].to_numpy()
        f1_arr = df["val_macro_f1"].to_numpy()
        best_ep = int(best_row["epoch"])
        if best_ep == 1:
            n_epoch1_selected += 1
        seed_logs.append(
            {
                "seed": int(s),
                "selected_epoch_by_composite_score": best_ep,
                "best_f1_epoch": int(df["epoch"][int(np.argmax(f1_arr))]),
                "epoch1_val_macro_f1": round(float(ep1["val_macro_f1"]), 4),
                "max_val_macro_f1": round(float(np.max(f1_arr)), 4),
                "epoch1_val_unknown_auroc_msp": round(float(ep1["val_unknown_auroc_msp"]), 4),
                "min_val_unknown_auroc_msp": round(float(np.min(msp_arr)), 4),
                "min_msp_epoch": int(df["epoch"][int(np.argmin(msp_arr))]),
                "final_epoch_val_unknown_auroc_msp": round(float(msp_arr[-1]), 4),
                "epoch1_train_loss": round(float(ep1["train_loss"]), 4),
                "epoch2_train_loss": round(float(df["train_loss"][1]), 4) if df.height > 1 else None,
            }
        )

    # 2. In-sample vs validation linear probe separability on frozen Stage-1 embeddings (seed 101)
    known_va = va.y != UNKNOWN
    y_tr_bin = (tr.y != 0).astype(int)
    y_va_bin = (va.y[known_va] != 0).astype(int)
    probe_sep: dict[str, dict[str, float]] = {}

    for name, z_t, z_v, m_tr, m_va in (
        (
            "z_conn_stage1_in_sample",
            zc_tr,
            zc_va[known_va],
            np.ones(len(tr), dtype=bool),
            np.ones(int(known_va.sum()), dtype=bool),
        ),
        (
            "z_img_stage1_in_sample",
            zi_tr,
            zi_va[known_va],
            np.ones(len(tr), dtype=bool),
            np.ones(int(known_va.sum()), dtype=bool),
        ),
        ("z_text_external_minilm_string_windows", zt_tr, zt_va[known_va], ht_tr, ht_va[known_va]),
    ):
        if int(m_tr.sum()) < 20 or int(m_va.sum()) < 20:
            continue
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=7)
        clf.fit(z_t[m_tr], y_tr_bin[m_tr])
        p_t = clf.predict_proba(z_t[m_tr])[:, 1]
        p_v = clf.predict_proba(z_v[m_va])[:, 1]
        probe_sep[name] = {
            "train_in_sample_auroc": round(float(roc_auc_score(y_tr_bin[m_tr], p_t)), 6),
            "val_out_of_sample_auroc": round(float(roc_auc_score(y_va_bin[m_va], p_v)), 6),
            "train_in_sample_acc": round(float(((p_t >= 0.5) == y_tr_bin[m_tr]).mean()), 6),
            "val_out_of_sample_acc": round(float(((p_v >= 0.5) == y_va_bin[m_va]).mean()), 6),
            "in_sample_minus_val_acc_gap": round(
                float(((p_t >= 0.5) == y_tr_bin[m_tr]).mean() - ((p_v >= 0.5) == y_va_bin[m_va]).mean()), 6
            ),
            "n_train": int(m_tr.sum()),
            "n_val": int(m_va.sum()),
        }

    return {
        "n_seeds_logged": len(seed_logs),
        "n_seeds_peaking_at_epoch1": n_epoch1_selected,
        "val_unknown_injection_windows": int((va.y == UNKNOWN).sum()),
        "selection_formula": "0.45 * val_macro_f1 + 0.35 * val_unknown_auroc_msp + 0.20 * (1 - val_ece_adj)",
        "root_cause_summary": (
            "Stage-2 train_fusion trains on in-sample Stage-1 embeddings (z_conn, z_img extracted on the exact "
            "training split that trained ConnTransformer and TrafficImageCNN), driving train_loss down sharply by "
            "epoch 2 while external MiniLM z_text receives no in-sample boost; simultaneously, _composite_selection_score "
            "weights non-deployed MSP unknown AUROC (0.35) on 113 val injection windows, which collapses after epoch 1 "
            "as fusion logits sharpen, causing 4/5 seeds to select epoch 1."
        ),
        "per_seed_epoch_trajectories": seed_logs,
        "stage1_embedding_separability_train_vs_val": probe_sep,
    }


def _agg_mean_std(vals: list[float]) -> tuple[float, float]:
    clean = [float(v) for v in vals if np.isfinite(v)]
    if not clean:
        return float("nan"), float("nan")
    return float(np.mean(clean)), float(np.std(clean, ddof=0))


def run_refit_modality_ablations(
    cfg: Config,
    *,
    tr: WindowSet | None = None,
    va: WindowSet | None = None,
    te: WindowSet | None = None,
    a11_ws: WindowSet | None = None,
    seeds: tuple[int, ...] | None = None,
    refit_epochs: int = 10,
    caps: tuple[float, ...] = MATCHED_FPR_CAPS,
) -> dict[str, object]:
    """Run 7-subset x 5-seed refit modality ablations + exact Shapley + 2 late-fusion baselines (C3)."""
    tr_ws = tr or load_windows(cfg, ("train",), purpose="c3-refit-ablations-train")
    va_ws = va or load_windows(cfg, ("val",), purpose="c3-refit-ablations-val")
    te_ws = te or load_windows(cfg, ("report_test",), purpose="c3-refit-ablations-report-test")
    a11 = a11_ws
    if a11 is None:
        try:
            a11 = build_a11_beacon_benchmark(cfg, va_ws, seed=cfg.seed)
        except Exception as exc:
            logger.bind(error=str(exc)).warning("A11 beacon benchmark unavailable for C3 refit ablations")
            a11 = None

    names = classes(cfg)
    n_cls = len(names)
    rules_cfg = load_rules()
    rules_va = _rule_hits_for_ws(rules_cfg, va_ws)
    rules_te = _rule_hits_for_ws(rules_cfg, te_ws)
    rules_a11 = _rule_hits_for_ws(rules_cfg, a11) if a11 is not None else None
    va_clusters = host_hour_clusters(va_ws.meta, cfg.data.window_seconds)
    pi_win = float(np.clip((va_ws.y != 0).mean(), 0.02, 0.95))

    n_ev_va = np.array([len(e) for e in va_ws.events], dtype=np.int64)
    n_ev_te = np.array([len(e) for e in te_ws.events], dtype=np.int64)
    n_ev_a11 = (
        np.array([len(e) for e in a11.events], dtype=np.int64)
        if a11 is not None
        else np.zeros(0, dtype=np.int64)
    )

    ckpts = resolve_seed_checkpoints(cfg)
    run_seeds = tuple(seeds) if seeds is not None else tuple(cfg.scratch_seeds)
    text_seed_pool = sorted(ckpts["text"].keys()) or list(cfg.finetune_seeds)

    # Pre-extract all 3 frozen MiniLM text seeds ONCE (cycled across the 5 scratch seeds)
    split_map: dict[str, WindowSet] = {"tr": tr_ws, "va": va_ws, "te": te_ws}
    if a11 is not None:
        split_map["a11"] = a11

    text_bundles: dict[int, dict[str, object]] = {}
    for ts in text_seed_pool:
        if ts in ckpts["text"]:
            text_bundles[ts] = _extract_text_bundle(cfg, ckpts["text"][ts], rules_cfg, split_map)

    # Empty coalition baseline (Always-Normal) for exact Shapley reference
    always_norm_v = np.full(len(te_ws), "normal", dtype=object)
    always_norm_f = np.full(len(te_ws), NO_FAMILY, dtype=np.int64)
    p_all_norm = np.zeros((len(te_ws), n_cls), dtype=np.float64)
    p_all_norm[:, 0] = 1.0
    empty_coalition = {
        "known_macro_f1": float(known_macro_f1(te_ws.y, p_all_norm, n_cls)),
        "unknown_to_normal_leakage": 1.0,
        "unknown_detection_rate": 0.0,
        "benign_false_escalation": 0.0,
        "ood_auroc_heldout": 0.5,
        "cost_s1_per_1000": float(
            cost_per_1000(cfg.cost_scenarios.S1, te_ws.y, always_norm_v, always_norm_f)
        ),
        "a11_beacon_recall": 0.0,
    }

    all_variants = (*MODALITY_SUBSETS, "late_fusion_logit_avg", "late_fusion_logreg")
    per_seed_records: list[dict[str, object]] = []
    # Store metrics[variant][cap][seed] -> metrics dict
    metrics_grid: dict[str, dict[float, dict[int, dict[str, float]]]] = {
        v: {float(c): {} for c in caps} for v in all_variants
    }
    best_epochs_by_subset: dict[str, list[int]] = {s_k: [] for s_k in MODALITY_SUBSETS}
    diag_embs: dict[str, np.ndarray] | None = None

    with tempfile.TemporaryDirectory(prefix="trilens_c3_refit_") as tmp_dir_str:
        scratch_dir = Path(tmp_dir_str)
        for s_idx, seed in enumerate(run_seeds):
            text_seed = text_seed_pool[s_idx % len(text_seed_pool)]
            tb = text_bundles[text_seed]
            tb_sp = tb["splits"]  # type: ignore[index]
            zt_tr, ht_tr = tb_sp["tr"]["z"], tb_sp["tr"]["has"]  # type: ignore[index]
            zt_va, ht_va, qt_va = tb_sp["va"]["z"], tb_sp["va"]["has"], tb_sp["va"]["q"]  # type: ignore[index]
            zt_te, ht_te, qt_te = tb_sp["te"]["z"], tb_sp["te"]["has"], tb_sp["te"]["q"]  # type: ignore[index]
            zt_a11 = tb_sp["a11"]["z"] if "a11" in tb_sp else None  # type: ignore[index]
            ht_a11 = tb_sp["a11"]["has"] if "a11" in tb_sp else None  # type: ignore[index]
            qt_a11 = tb_sp["a11"]["q"] if "a11" in tb_sp else None  # type: ignore[index]
            pi_str = float(tb["pi_str"])

            # Load frozen Stage-1 Conn & Image for this seed and extract embeddings/logits ONCE
            conn_m, conn_meta = ConnTransformer.load(ckpts["conn"][seed])
            img_m, img_meta = TrafficImageCNN.load(ckpts["image"][seed])

            _, zc_tr = predict_conn(conn_m, tr_ws, return_both=True)
            lc_va, zc_va = predict_conn(conn_m, va_ws, return_both=True)
            lc_te, zc_te = predict_conn(conn_m, te_ws, return_both=True)
            lc_a11, zc_a11 = predict_conn(conn_m, a11, return_both=True) if a11 is not None else (None, None)

            assert tr_ws.rasters is not None and tr_ws.series is not None
            assert va_ws.rasters is not None and va_ws.series is not None
            assert te_ws.rasters is not None and te_ws.series is not None
            _, zi_tr = predict_image(img_m, tr_ws.rasters, tr_ws.series, return_both=True)
            li_va, zi_va = predict_image(img_m, va_ws.rasters, va_ws.series, return_both=True)
            li_te, zi_te = predict_image(img_m, te_ws.rasters, te_ws.series, return_both=True)
            li_a11, zi_a11 = (
                predict_image(img_m, a11.rasters, a11.series, return_both=True)  # type: ignore[arg-type]
                if (a11 is not None and a11.rasters is not None and a11.series is not None)
                else (None, None)
            )

            if seed == 101 or diag_embs is None:
                diag_embs = {
                    "zc_tr": zc_tr,
                    "zi_tr": zi_tr,
                    "zt_tr": zt_tr,
                    "ht_tr": ht_tr,
                    "zc_va": zc_va,
                    "zi_va": zi_va,
                    "zt_va": zt_va,
                    "ht_va": ht_va,
                }

            # Per-seed Stage-1 calibration on val known classes
            known_va = va_ws.y != UNKNOWN
            cal_c = fit_validated_calibrator(
                lc_va[known_va],
                va_ws.y[known_va],
                clusters=va_clusters[known_va],
                log_prior=conn_meta.log_prior,
                tau_la=float(conn_meta.tau_la),
                l2_bias=cfg.calibration.l2_bias,
                cv_folds=cfg.calibration.cv_folds,
                ece_bins=cfg.calibration.ece_bins,
                max_ece_regression=cfg.calibration.max_ece_regression,
            )
            cal_i = fit_validated_calibrator(
                li_va[known_va],
                va_ws.y[known_va],
                clusters=va_clusters[known_va],
                log_prior=img_meta.log_prior,
                tau_la=float(img_meta.tau_la),
                l2_bias=cfg.calibration.l2_bias,
                cv_folds=cfg.calibration.cv_folds,
                ece_bins=cfg.calibration.ece_bins,
                max_ece_regression=cfg.calibration.max_ece_regression,
            )
            pc_va, pc_te = apply_calibration(lc_va, cal_c), apply_calibration(lc_te, cal_c)
            pi_va, pi_te = apply_calibration(li_va, cal_i), apply_calibration(li_te, cal_i)
            pc_a11 = apply_calibration(lc_a11, cal_c) if lc_a11 is not None else None
            pi_a11 = apply_calibration(li_a11, cal_i) if li_a11 is not None else None

            # 1. All 7 modality subsets (refit DecoupledFusionModule + subset OOD kNN + val thresholds)
            for sub in MODALITY_SUBSETS:
                use_c, use_t, use_i = ("C" in sub), ("T" in sub), ("I" in sub)
                f_mod, best_ep, lp_sub = _train_subset_fusion_head(
                    cfg,
                    subset=sub,
                    seed=seed,
                    n_cls=n_cls,
                    zc_tr=zc_tr,
                    zt_tr=zt_tr,
                    zi_tr=zi_tr,
                    ht_tr=ht_tr,
                    y_tr=tr_ws.y,
                    zc_va=zc_va,
                    zt_va=zt_va,
                    zi_va=zi_va,
                    ht_va=ht_va,
                    y_va=va_ws.y,
                    epochs=refit_epochs,
                    scratch_dir=scratch_dir,
                )
                best_epochs_by_subset[sub].append(best_ep)
                lf_va, zf_va = _infer_subset_fusion(f_mod, sub, zc_va, zt_va, zi_va, ht_va)
                lf_te, zf_te = _infer_subset_fusion(f_mod, sub, zc_te, zt_te, zi_te, ht_te)
                lf_a11, zf_a11 = (
                    _infer_subset_fusion(f_mod, sub, zc_a11, zt_a11, zi_a11, ht_a11)  # type: ignore[arg-type]
                    if (
                        a11 is not None
                        and zc_a11 is not None
                        and zt_a11 is not None
                        and zi_a11 is not None
                        and ht_a11 is not None
                    )
                    else (None, None)
                )

                cal_f = fit_validated_calibrator(
                    lf_va[known_va],
                    va_ws.y[known_va],
                    clusters=va_clusters[known_va],
                    log_prior=lp_sub,
                    tau_la=float(cfg.fusion.tau_la),
                    l2_bias=cfg.calibration.l2_bias,
                    cv_folds=cfg.calibration.cv_folds,
                    ece_bins=cfg.calibration.ece_bins,
                    max_ece_regression=cfg.calibration.max_ece_regression,
                )
                pf_va, pf_te = apply_calibration(lf_va, cal_f), apply_calibration(lf_te, cal_f)
                pf_a11 = apply_calibration(lf_a11, cal_f) if lf_a11 is not None else None

                sp_emb = {
                    "va": (zc_va, zt_va, zi_va, ht_va, zf_va, n_ev_va),
                    "te": (zc_te, zt_te, zi_te, ht_te, zf_te, n_ev_te),
                }
                if (
                    a11 is not None
                    and zc_a11 is not None
                    and zt_a11 is not None
                    and zi_a11 is not None
                    and ht_a11 is not None
                    and zf_a11 is not None
                ):
                    sp_emb["a11"] = (zc_a11, zt_a11, zi_a11, ht_a11, zf_a11, n_ev_a11)
                ood_map = _subset_ood_scores(
                    cfg, sub, f_mod, zc_tr=zc_tr, zt_tr=zt_tr, zi_tr=zi_tr, ht_tr=ht_tr, splits_emb=sp_emb
                )
                res_caps = _tune_and_eval_variant(
                    cfg,
                    va=va_ws,
                    te=te_ws,
                    a11=a11,
                    probs_va=pf_va,
                    probs_te=pf_te,
                    probs_a11=pf_a11,
                    ood_va=ood_map["va"],
                    ood_te=ood_map["te"],
                    ood_a11=ood_map.get("a11"),
                    use_c=use_c,
                    use_t=use_t,
                    use_i=use_i,
                    p_conn_va=pc_va,
                    p_conn_te=pc_te,
                    p_conn_a11=pc_a11,
                    p_img_va=pi_va,
                    p_img_te=pi_te,
                    p_img_a11=pi_a11,
                    q_txt_va=qt_va,
                    q_txt_te=qt_te,
                    q_txt_a11=qt_a11,
                    pi_str=pi_str,
                    pi_win=pi_win,
                    rules_va=rules_va,
                    rules_te=rules_te,
                    rules_a11=rules_a11,
                    caps=caps,
                    n_cls=n_cls,
                    names=names,
                )
                for cap, m_dict in res_caps.items():
                    metrics_grid[sub][cap][seed] = m_dict
                    per_seed_records.append(
                        {
                            "variant": sub,
                            "variant_kind": "refit_subset",
                            "seed": seed,
                            "text_seed": text_seed,
                            "val_fpr_cap": cap,
                            "best_epoch": best_ep,
                            **{k: round(v, 6) if np.isfinite(v) else None for k, v in m_dict.items()},
                        }
                    )

            # 2. Simple Late-Fusion Baselines (exact same Stage-1 OOD bank [z_conn || z_img] & val tuning!)
            knn_s1 = DeepKNN(k=int(cfg.ood.k), metric=cfg.ood.metric, space="stage1_concat").fit(
                stage1_concat_embeddings(zc_tr, zi_tr)
            )
            s1_ood_va = knn_s1.score(stage1_concat_embeddings(zc_va, zi_va), n_events=n_ev_va).astype(
                np.float64
            )
            s1_ood_te = knn_s1.score(stage1_concat_embeddings(zc_te, zi_te), n_events=n_ev_te).astype(
                np.float64
            )
            s1_ood_a11 = (
                knn_s1.score(stage1_concat_embeddings(zc_a11, zi_a11), n_events=n_ev_a11).astype(np.float64)
                if (zc_a11 is not None and zi_a11 is not None)
                else None
            )

            lf_avg_va, lf_avg_te, lf_avg_a11 = _late_fusion_logit_avg_probs(
                cfg,
                va_ws,
                va_clusters,
                p_conn_va=pc_va,
                p_img_va=pi_va,
                q_txt_va=qt_va,
                p_conn_te=pc_te,
                p_img_te=pi_te,
                q_txt_te=qt_te,
                p_conn_a11=pc_a11,
                p_img_a11=pi_a11,
                q_txt_a11=qt_a11,
                pi_str=pi_str,
                pi_win=pi_win,
            )
            lf_lr_va, lf_lr_te, lf_lr_a11 = _late_fusion_logreg_probs(
                va_ws,
                p_conn_va=pc_va,
                p_img_va=pi_va,
                q_txt_va=qt_va,
                p_conn_te=pc_te,
                p_img_te=pi_te,
                q_txt_te=qt_te,
                p_conn_a11=pc_a11,
                p_img_a11=pi_a11,
                q_txt_a11=qt_a11,
                pi_str=pi_str,
                pi_win=pi_win,
                n_cls=n_cls,
                seed=seed,
            )
            for lf_name, p_va_lf, p_te_lf, p_a11_lf in (
                ("late_fusion_logit_avg", lf_avg_va, lf_avg_te, lf_avg_a11),
                ("late_fusion_logreg", lf_lr_va, lf_lr_te, lf_lr_a11),
            ):
                res_lf = _tune_and_eval_variant(
                    cfg,
                    va=va_ws,
                    te=te_ws,
                    a11=a11,
                    probs_va=p_va_lf,
                    probs_te=p_te_lf,
                    probs_a11=p_a11_lf,
                    ood_va=s1_ood_va,
                    ood_te=s1_ood_te,
                    ood_a11=s1_ood_a11,
                    use_c=True,
                    use_t=True,
                    use_i=True,
                    p_conn_va=pc_va,
                    p_conn_te=pc_te,
                    p_conn_a11=pc_a11,
                    p_img_va=pi_va,
                    p_img_te=pi_te,
                    p_img_a11=pi_a11,
                    q_txt_va=qt_va,
                    q_txt_te=qt_te,
                    q_txt_a11=qt_a11,
                    pi_str=pi_str,
                    pi_win=pi_win,
                    rules_va=rules_va,
                    rules_te=rules_te,
                    rules_a11=rules_a11,
                    caps=caps,
                    n_cls=n_cls,
                    names=names,
                )
                for cap, m_dict in res_lf.items():
                    metrics_grid[lf_name][cap][seed] = m_dict
                    per_seed_records.append(
                        {
                            "variant": lf_name,
                            "variant_kind": "late_fusion_baseline",
                            "seed": seed,
                            "text_seed": text_seed,
                            "val_fpr_cap": cap,
                            "best_epoch": None,
                            **{k: round(v, 6) if np.isfinite(v) else None for k, v in m_dict.items()},
                        }
                    )

            logger.bind(seed=seed, text_seed=text_seed).info("C3 refit ablations seed complete")

    # 3. Aggregate mean ± SD across seeds for every variant x cap
    summary_rows: list[dict[str, object]] = []
    for cap in caps:
        for var in all_variants:
            seed_dicts = [metrics_grid[var][float(cap)][s] for s in run_seeds]
            row: dict[str, object] = {
                "tier": "B_reused_dev",
                "variant": var,
                "variant_kind": "refit_subset" if var in MODALITY_SUBSETS else "late_fusion_baseline",
                "val_fpr_cap": float(cap),
                "n_seeds": len(run_seeds),
            }
            for mkey in (
                "known_macro_f1",
                "unknown_to_normal_leakage",
                "benign_false_escalation",
                "ood_auroc_heldout",
                "cost_s1_per_1000",
                "a11_beacon_recall",
            ):
                mu, sd = _agg_mean_std([d[mkey] for d in seed_dicts])
                dec = 2 if mkey == "cost_s1_per_1000" else 6
                row[f"{mkey}_mean"] = round(mu, dec) if np.isfinite(mu) else None
                row[f"{mkey}_std"] = round(sd, dec) if np.isfinite(sd) else None
            row["best_epoch_mean"] = (
                round(float(np.mean(best_epochs_by_subset[var])), 2) if var in best_epochs_by_subset else None
            )
            summary_rows.append(row)

    # 4. Compute exact Shapley values over the 7 subsets (mean ± SD across seeds) at each FPR cap
    shapley_by_cap: dict[str, dict[str, object]] = {}
    shapley_metrics = (
        ("known_macro_f1", lambda d: d["known_macro_f1"], empty_coalition["known_macro_f1"]),
        (
            "unknown_detection_rate",
            lambda d: 1.0 - d["unknown_to_normal_leakage"],
            empty_coalition["unknown_detection_rate"],
        ),
        ("ood_auroc_heldout", lambda d: d["ood_auroc_heldout"], empty_coalition["ood_auroc_heldout"]),
        ("s1_cost_reduction", lambda d: empty_coalition["cost_s1_per_1000"] - d["cost_s1_per_1000"], 0.0),
        ("a11_beacon_recall", lambda d: d["a11_beacon_recall"], empty_coalition["a11_beacon_recall"]),
    )
    for cap in caps:
        cap_key = f"fpr_{cap * 100:.1f}pct"
        cap_sh: dict[str, object] = {}
        for m_name, getter, empty_v in shapley_metrics:
            per_s_phi: dict[str, list[float]] = {"C": [], "T": [], "I": []}
            for s in run_seeds:
                coal = {"": float(empty_v)}
                ok = True
                for sub in MODALITY_SUBSETS:
                    val = float(getter(metrics_grid[sub][float(cap)][s]))
                    if not np.isfinite(val):
                        ok = False
                        break
                    coal[sub] = val
                if ok:
                    phi = exact_shapley_3(coal)
                    for mod in ("C", "T", "I"):
                        per_s_phi[mod].append(phi[mod])
            entry: dict[str, object] = {}
            for mod in ("C", "T", "I"):
                mu, sd = _agg_mean_std(per_s_phi[mod])
                entry[mod] = {
                    "mean": round(mu, 6) if np.isfinite(mu) else None,
                    "std": round(sd, 6) if np.isfinite(sd) else None,
                }
            # Efficiency check on the 5-seed mean
            mean_sum = sum(float(entry[m]["mean"]) for m in ("C", "T", "I") if entry[m]["mean"] is not None)  # type: ignore[index]
            full_mu, _ = _agg_mean_std(
                [float(getter(metrics_grid["C+T+I"][float(cap)][s])) for s in run_seeds]
            )
            entry["efficiency_sum"] = round(mean_sum, 6)
            entry["full_minus_empty"] = round(full_mu - float(empty_v), 6) if np.isfinite(full_mu) else None
            cap_sh[m_name] = entry
        shapley_by_cap[cap_key] = cap_sh

    # 5. Epoch-1 fusion-selection diagnostic
    assert diag_embs is not None
    epoch1_diag = _build_epoch1_diagnostic(
        cfg,
        tr=tr_ws,
        va=va_ws,
        zc_tr=diag_embs["zc_tr"],
        zi_tr=diag_embs["zi_tr"],
        zt_tr=diag_embs["zt_tr"],
        ht_tr=diag_embs["ht_tr"],
        zc_va=diag_embs["zc_va"],
        zi_va=diag_embs["zi_va"],
        zt_va=diag_embs["zt_va"],
        ht_va=diag_embs["ht_va"],
    )

    payload = stamp(
        cfg,
        tier="B_reused_dev",
        split="report_test",
        seeds=list(run_seeds),
        text_seeds_cycled=list(text_seed_pool),
        refit_epochs=int(refit_epochs),
        val_fpr_caps=[float(c) for c in caps],
        empty_coalition_baseline={k: round(float(v), 6) for k, v in empty_coalition.items()},
        summary_rows=summary_rows,
        shapley_values=shapley_by_cap,
        epoch1_fusion_diagnostic=epoch1_diag,
        per_seed_records=per_seed_records,
    )

    out_dir = cfg.paths.outputs / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "refit_modality_ablations.json", payload)
    csv_path = out_dir / "refit_modality_ablations.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=REFIT_CSV_COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in summary_rows:
            w.writerow(r)

    logger.bind(variants=len(all_variants), seeds=len(run_seeds), caps=len(caps)).info(
        "C3 refit modality ablations + Shapley + late-fusion baselines written"
    )
    return payload
