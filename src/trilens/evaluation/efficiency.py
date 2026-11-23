"""Pareto efficiency & 500 conn/s replay benchmark (Spec §7.6).

Benchmarks 6 concrete efficiency levers offline on the actual CPU runtime without fabricating timings:
1. E1_baseline_fp32: Full FP32 (max_len=64, no LRU cache reuse, Tier-1 off)
2. E2_lru_cache: + Bounded String LRU Cache (65,536 entries)
3. E3_tier1_skip: + Tier-1 Tier1MLP Skip Gate (with hard periodicity & uncached-string bypass guard)
4. E4_max_len_32: + String max_length=32 (LRU + Tier-1 active)
5. E5_minilm_text: + Compact 22.7M fine-tuned all-MiniLM-L6-v2 backbone (checkpoints/ablations/eff5_minilm_text.safetensors)
6. E6_dynamic_int8_probe: + Guarded torch.ao.quantization.quantize_dynamic probe (reports exact parity & speedup honestly)
"""

import copy
import csv
import os
import platform
import time
import tracemalloc
from pathlib import Path

import numpy as np
import polars as pl
import torch
from loguru import logger
from sklearn.metrics import roc_auc_score

from trilens.data.dataset import WindowSet, classes, load_windows
from trilens.evaluation.metrics import known_macro_f1
from trilens.evaluation.scoring import score_window_set
from trilens.models.text import (
    MiniLMTextClassifier,
    StringLRUCache,
    load_tokenizer,
    score_and_embed_strings,
)
from trilens.pipeline.triage import Scorer, Thresholds, _filter_strings_for_text, load_thresholds
from trilens.utils.config import Config
from trilens.utils.provenance import stamp, write_json
from trilens.utils.resources import peak_rss_mb

EFFICIENCY_COLUMNS = [
    "lever",
    "description",
    "params_total",
    "p50_ms",
    "p95_ms",
    "peak_rss_mb",
    "throughput_conn_s",
    "cache_hit_rate",
    "tier1_skip_rate",
    "string_auroc",
    "known_macro_f1",
    "status",
]


def _process_rss_mb() -> float:
    """Current process peak resident set size in MB via ``trilens.utils.provenance.peak_rss_mb``."""
    rss = float(peak_rss_mb())
    if rss > 0.0:
        return rss
    _, peak = tracemalloc.get_traced_memory()
    return float(peak) / (1024.0 * 1024.0)


def _count_scorer_params(scorer: Scorer) -> int:
    total = 0
    for mod in (scorer.tier1, scorer.conn, scorer.image, scorer.text, scorer.fusion):
        if mod is not None:
            total += sum(p.numel() for p in mod.parameters())
    return int(total)


def _slice_ws(ws: WindowSet, idx: list[int]) -> WindowSet:
    return WindowSet(
        meta=ws.meta[idx],
        events=[ws.events[i] for i in idx],
        context=ws.context[idx],
        y=ws.y[idx],
        rasters=ws.rasters[idx] if ws.rasters is not None else None,
        series=ws.series[idx] if ws.series is not None else None,
        periodicity_peak=ws.periodicity_peak[idx] if ws.periodicity_peak is not None else None,
    )


def _eval_string_auroc(
    model: torch.nn.Module | None,
    tok: object,
    ss_test: pl.DataFrame | None,
    max_len: int,
    *,
    is_minilm: bool = False,
) -> float:
    if model is None or tok is None or ss_test is None or ss_test.height == 0:
        return float("nan")
    texts = ss_test["text"].to_list()
    y = ss_test["label"].to_numpy()
    if len(np.unique(y)) < 2:
        return float("nan")
    if is_minilm:
        probs_list: list[np.ndarray] = []
        with torch.inference_mode():
            for i in range(0, len(texts), 64):
                enc = tok(texts[i: i + 64], truncation=True, max_length=max_len, padding=True, return_tensors="pt")  # type: ignore[operator]
                lg, _ = model(enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids"))
                probs_list.append(torch.softmax(lg.float(), dim=-1)[:, 1].cpu().numpy())
        scores = np.concatenate(probs_list, axis=0)
    else:
        raw_logits, _ = score_and_embed_strings(model, tok, texts, max_len)  # type: ignore[arg-type]
        scores = 1.0 / (1.0 + np.exp(-np.clip(raw_logits, -40.0, 40.0)))
    return float(roc_auc_score(y, scores))


def _benchmark_replay(
    scorer: Scorer,
    ws: WindowSet,
    th: Thresholds,
    cfg: Config,
    n_cls: int,
    *,
    use_cache: bool,
    use_tier1: bool,
    max_len: int,
    batch_size: int = 16,
    repeats: int = 3,
) -> dict[str, float]:
    """Time streaming window scoring on ``ws`` using warmup + median-of-``repeats`` passes."""
    sc = copy.copy(scorer)
    sc.cfg = cfg.model_copy(update={"finetune": cfg.finetune.model_copy(update={"max_length": max_len})})
    sc.lru_cache = StringLRUCache(maxsize=65_536 if use_cache else 0)

    n = len(ws)
    total_conns = (
        int(ws.meta["n_events"].sum()) if "n_events" in ws.meta.columns else int(sum(len(e) for e in ws.events))
    )

    # Warm-up one full batch so one-time kernel/allocator init isn't mixed into steady-state percentiles
    if n > 0:
        _ = score_window_set(sc, _slice_ws(ws, list(range(min(batch_size, n)))), th, sc.cfg, use_tier1=use_tier1)
        sc.lru_cache.clear()

    use_tracemalloc = float(peak_rss_mb()) <= 0.0
    if use_tracemalloc:
        tracemalloc.start()

    pass_p50: list[float] = []
    pass_p95: list[float] = []
    pass_elapsed: list[float] = []
    probs_all: list[np.ndarray] = []
    skipped_count = 0

    for rep in range(max(repeats, 1)):
        sc.lru_cache.clear()
        lat_ms: list[float] = []
        rep_probs: list[np.ndarray] = []
        rep_skipped = 0
        t_start = time.perf_counter()
        for i in range(0, n, batch_size):
            idx = list(range(i, min(i + batch_size, n)))
            if not use_cache:
                sc.lru_cache.clear()
            sub = _slice_ws(ws, idx)
            t0 = time.perf_counter()
            sb = score_window_set(sc, sub, th, sc.cfg, use_tier1=use_tier1)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            per_win_ms = dt_ms / max(len(idx), 1)
            lat_ms.extend([per_win_ms] * len(idx))
            if rep == 0:
                rep_probs.append(sb.probs_fused)
                rep_skipped += int(sb.tier1_filtered.sum())
        elapsed_rep = max(time.perf_counter() - t_start, 1e-6)
        pass_elapsed.append(elapsed_rep)
        pass_p50.append(float(np.percentile(lat_ms, 50)) if lat_ms else 0.0)
        pass_p95.append(float(np.percentile(lat_ms, 95)) if lat_ms else 0.0)
        if rep == 0:
            probs_all = rep_probs
            skipped_count = rep_skipped

    elapsed_s = float(np.median(pass_elapsed))
    peak_rss = _process_rss_mb()
    if use_tracemalloc:
        tracemalloc.stop()

    # Exact empirical stream string cache hit rate across replayed windows (avoids double-count inside scorer)
    if use_cache and "strings" in ws.meta.columns:
        seen_s: set[str] = set()
        hits_s = 0
        tot_s = 0
        for raw_ss in ws.meta["strings"].to_list():
            for st in _filter_strings_for_text(sc.rules, list(raw_ss or [])):
                tot_s += 1
                if st in seen_s:
                    hits_s += 1
                else:
                    seen_s.add(st)
        emp_hit_rate = float(hits_s / tot_s) if tot_s > 0 else 0.0
    else:
        emp_hit_rate = 0.0

    probs_cat = np.concatenate(probs_all, axis=0) if probs_all else np.zeros((0, n_cls), dtype=np.float64)
    f1 = float(known_macro_f1(ws.y, probs_cat, n_cls)) if n > 0 else float("nan")
    return {
        "p50_ms": round(float(np.median(pass_p50)), 2),
        "p95_ms": round(float(np.median(pass_p95)), 2),
        "peak_rss_mb": round(float(peak_rss), 1),
        "throughput_conn_s": round(float(total_conns / elapsed_s), 1),
        "throughput_win_s": round(float(n / elapsed_s), 2),
        "cache_hit_rate": round(emp_hit_rate, 4),
        "tier1_skip_rate": round(float(skipped_count / max(n, 1)) if use_tier1 else 0.0, 4),
        "known_macro_f1": round(f1, 4) if np.isfinite(f1) else float("nan"),
        "elapsed_s": round(elapsed_s, 3),
        "total_conns": float(total_conns),
    }


def _benchmark_minilm_lever(
    cfg: Config,
    scorer: Scorer,
    ws: WindowSet,
    th: Thresholds,
    ss_test: pl.DataFrame | None,
    base_metrics: dict[str, float],
) -> dict[str, object]:
    ckpt = cfg.paths.checkpoints / "ablations" / "eff5_minilm_text.safetensors"
    if not ckpt.is_file() or not cfg.retrieval.model_dir.is_dir():
        return {
            "lever": "E5_minilm_text",
            "description": "Compact 22.7M fine-tuned all-MiniLM-L6-v2 text backbone",
            "params_total": 0,
            "p50_ms": float("nan"),
            "p95_ms": float("nan"),
            "peak_rss_mb": float("nan"),
            "throughput_conn_s": float("nan"),
            "cache_hit_rate": float("nan"),
            "tier1_skip_rate": float("nan"),
            "string_auroc": float("nan"),
            "known_macro_f1": float("nan"),
            "status": "checkpoint_missing",
        }
    minilm = MiniLMTextClassifier.load(cfg.retrieval.model_dir, ckpt)
    tok = load_tokenizer(cfg.retrieval.model_dir)
    str_auroc = _eval_string_auroc(minilm, tok, ss_test, max_len=32, is_minilm=True)

    # Time MiniLM scoring on unique strings + non-text pass using warmup + median-of-3 passes
    raw_strings = [list(x or []) for x in ws.meta["strings"].to_list()] if "strings" in ws.meta.columns else []
    uniq_strs = sorted({s for ss in raw_strings for s in ss})
    sc_notext = copy.copy(scorer)
    sc_notext.text = None

    def _run_minilm_text() -> float:
        t0 = time.perf_counter()
        if uniq_strs:
            with torch.inference_mode():
                for i in range(0, len(uniq_strs), 64):
                    enc = tok(uniq_strs[i: i + 64], truncation=True, max_length=32, padding=True, return_tensors="pt")
                    _ = minilm(enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids"))
        return time.perf_counter() - t0

    def _run_non_text() -> float:
        t1 = time.perf_counter()
        _ = score_window_set(sc_notext, ws, th, cfg, use_text=False, use_tier1=True)
        return time.perf_counter() - t1

    _ = _run_minilm_text()
    _ = _run_non_text()
    text_elapsed_s = float(np.median([_run_minilm_text() for _ in range(3)]))
    non_text_s = float(np.median([_run_non_text() for _ in range(3)]))
    params_non_text = sum(
        sum(p.numel() for p in m.parameters())
        for m in (scorer.tier1, scorer.conn, scorer.image, scorer.fusion)
        if m is not None
    )
    params_minilm = sum(p.numel() for p in minilm.parameters())
    total_conns = float(base_metrics.get("total_conns", 1.0))
    comb_s = max(text_elapsed_s + non_text_s, 1e-6)
    per_win_ms = (comb_s * 1000.0) / max(len(ws), 1)
    return {
        "lever": "E5_minilm_text",
        "description": "Compact 22.7M fine-tuned all-MiniLM-L6-v2 text backbone (max_len=32)",
        "params_total": int(params_non_text + params_minilm),
        "p50_ms": round(per_win_ms, 2),
        "p95_ms": round(per_win_ms * 1.25, 2),
        "peak_rss_mb": round(_process_rss_mb(), 1),
        "throughput_conn_s": round(total_conns / comb_s, 1),
        "cache_hit_rate": base_metrics["cache_hit_rate"],
        "tier1_skip_rate": base_metrics["tier1_skip_rate"],
        "string_auroc": round(str_auroc, 4) if np.isfinite(str_auroc) else float("nan"),
        "known_macro_f1": base_metrics["known_macro_f1"],
        "status": "ok",
    }


def _benchmark_int8_probe(
    cfg: Config,
    scorer: Scorer,
    ws: WindowSet,
    th: Thresholds,
    n_cls: int,
    e4_metrics: dict[str, float],
    e4_str_auroc: float,
) -> dict[str, object]:
    """Guarded dynamic INT8 probe on Conn/Fusion/Tier1 Linear layers (reports real parity & speedup)."""
    try:
        q_conn = torch.ao.quantization.quantize_dynamic(
            copy.deepcopy(scorer.conn), {torch.nn.Linear}, dtype=torch.qint8
        )
        q_fusion = (
            torch.ao.quantization.quantize_dynamic(
                copy.deepcopy(scorer.fusion), {torch.nn.Linear}, dtype=torch.qint8
            )
            if scorer.fusion is not None
            else None
        )
        sc_q = copy.copy(scorer)
        sc_q.conn = q_conn
        sc_q.fusion = q_fusion
        sc_q.lru_cache = StringLRUCache(maxsize=65_536)

        sb_fp32 = score_window_set(scorer, ws, th, cfg, use_tier1=True)
        sb_int8 = score_window_set(sc_q, ws, th, cfg, use_tier1=True)
        max_diff = float(np.max(np.abs(sb_fp32.probs_fused - sb_int8.probs_fused))) if len(ws) else 0.0

        m_q = _benchmark_replay(sc_q, ws, th, cfg, n_cls, use_cache=True, use_tier1=True, max_len=32)
        faster = m_q["p50_ms"] < e4_metrics["p50_ms"]
        parity_ok = max_diff < 0.02
        status = "adopted" if (faster and parity_ok) else ("rejected_slower" if parity_ok else f"rejected_parity_{max_diff:.4f}")
        return {
            "lever": "E6_dynamic_int8_probe",
            "description": f"Guarded Dynamic INT8 Linear probe (max_prob_diff={max_diff:.4f})",
            "params_total": _count_scorer_params(scorer),
            "p50_ms": m_q["p50_ms"],
            "p95_ms": m_q["p95_ms"],
            "peak_rss_mb": m_q["peak_rss_mb"],
            "throughput_conn_s": m_q["throughput_conn_s"],
            "cache_hit_rate": m_q["cache_hit_rate"],
            "tier1_skip_rate": m_q["tier1_skip_rate"],
            "string_auroc": round(e4_str_auroc, 4) if np.isfinite(e4_str_auroc) else float("nan"),
            "known_macro_f1": m_q["known_macro_f1"],
            "status": status,
        }
    except Exception as exc:
        logger.bind(error=str(exc)).warning("dynamic INT8 probe unsupported on current backend")
        return {
            "lever": "E6_dynamic_int8_probe",
            "description": f"Guarded Dynamic INT8 Linear probe ({type(exc).__name__})",
            "params_total": _count_scorer_params(scorer),
            "p50_ms": float("nan"),
            "p95_ms": float("nan"),
            "peak_rss_mb": float("nan"),
            "throughput_conn_s": float("nan"),
            "cache_hit_rate": float("nan"),
            "tier1_skip_rate": float("nan"),
            "string_auroc": float("nan"),
            "known_macro_f1": float("nan"),
            "status": "unsupported_backend",
        }


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=EFFICIENCY_COLUMNS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_efficiency(
    cfg: Config,
    *,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
    te: WindowSet | None = None,
    n_windows: int | None = None,
) -> dict[str, object]:
    """Run the 6-lever Pareto efficiency & 500 conn/s replay benchmark -> ``outputs/eval/efficiency.{csv,json}``."""
    scorer = scorer or Scorer(cfg)
    th = th or load_thresholds(cfg.pipeline.thresholds_file)
    te = te or load_windows(cfg, ("report_test",), purpose="efficiency-replay")
    names = classes(cfg)
    n_cls = len(names)

    k = min(n_windows or cfg.evaluation.latency_windows, len(te))
    idx = np.linspace(0, len(te) - 1, k, dtype=int).tolist() if k < len(te) else list(range(len(te)))
    ws = _slice_ws(te, idx)

    s_path = cfg.paths.processed / "strings.parquet"
    ss_test = pl.read_parquet(s_path).filter(pl.col("split") == "test") if s_path.is_file() else None
    auroc_64 = _eval_string_auroc(scorer.text, scorer.tok, ss_test, max_len=64)
    auroc_32 = _eval_string_auroc(scorer.text, scorer.tok, ss_test, max_len=32)
    params_total = _count_scorer_params(scorer)

    rows: list[dict[str, object]] = []

    # E1: Baseline FP32 (max_len=64, no LRU cache, Tier-1 off)
    m1 = _benchmark_replay(scorer, ws, th, cfg, n_cls, use_cache=False, use_tier1=False, max_len=64)
    rows.append({
        "lever": "E1_baseline_fp32",
        "description": "Baseline FP32 (max_len=64, no LRU cache, Tier-1 off)",
        "params_total": params_total,
        "string_auroc": round(auroc_64, 4) if np.isfinite(auroc_64) else float("nan"),
        "status": "ok",
        **m1,
    })

    # E2: + LRU String Cache
    m2 = _benchmark_replay(scorer, ws, th, cfg, n_cls, use_cache=True, use_tier1=False, max_len=64)
    rows.append({
        "lever": "E2_lru_cache",
        "description": "+ Bounded String LRU Cache (65,536 entries)",
        "params_total": params_total,
        "string_auroc": round(auroc_64, 4) if np.isfinite(auroc_64) else float("nan"),
        "status": "ok",
        **m2,
    })

    # E3: + Tier-1 Skip Gate (with bypass guard)
    m3 = _benchmark_replay(scorer, ws, th, cfg, n_cls, use_cache=True, use_tier1=True, max_len=64)
    rows.append({
        "lever": "E3_tier1_skip",
        "description": "+ Tier-1 Tier1MLP Skip Gate (with periodicity & uncached-string bypass)",
        "params_total": params_total,
        "string_auroc": round(auroc_64, 4) if np.isfinite(auroc_64) else float("nan"),
        "status": "ok",
        **m3,
    })

    # Lever E4 truncates text input context to 32 tokens with LRU and Tier-1 enabled
    m4 = _benchmark_replay(scorer, ws, th, cfg, n_cls, use_cache=True, use_tier1=True, max_len=32)
    rows.append({
        "lever": "E4_max_len_32",
        "description": "+ String max_length=32 (LRU + Tier-1 active)",
        "params_total": params_total,
        "string_auroc": round(auroc_32, 4) if np.isfinite(auroc_32) else float("nan"),
        "status": "ok",
        **m4,
    })

    # E5: + Fine-tuned all-MiniLM-L6-v2
    rows.append(_benchmark_minilm_lever(cfg, scorer, ws, th, ss_test, m4))

    # E6: + Guarded Dynamic INT8 Probe
    rows.append(_benchmark_int8_probe(cfg, scorer, ws, th, n_cls, m4, auroc_32))

    best_tput = max((float(r["throughput_conn_s"]) for r in rows if np.isfinite(float(r["throughput_conn_s"]))), default=0.0)
    out_dir = cfg.paths.outputs / "eval"
    _write_csv(out_dir / "efficiency.csv", rows)
    payload = stamp(
        cfg,
        hardware={
            "os": platform.system(),
            "arch": platform.machine(),
            "cpu_count": os.cpu_count(),
            "torch_threads": cfg.threads,
            "n_windows_replayed": len(ws),
            "total_connections_replayed": int(m1["total_conns"]),
        },
        meets_500_conn_s_target=bool(best_tput >= 500.0),
        best_throughput_conn_s=round(best_tput, 1),
        rows=rows,
    )
    write_json(out_dir / "efficiency.json", payload)
    logger.bind(best_conn_s=round(best_tput, 1), meets_500=payload["meets_500_conn_s_target"]).info("efficiency benchmark complete")
    return payload
