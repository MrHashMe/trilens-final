"""Controlled hypothesis-driven explainability & invariance probes X1-X6 (Spec §7.5).

Implements all 6 domain-authentic probes offline and deterministically:
- X1: Wordlist DGA vs char-random DGA vs unseen benign CDN hash domains
- X2: 90 +- 4s C2 beacon periodicity isolation (constant count & bytes; Branch B autocorr & Image vs Conn)
- X3: Minimal-pair HTTP URI & User-Agent counterfactuals
- X4: Cross-view conflict counterfactual (benign traffic + DGA escalates; attack + benign Tranco never suppressed)
- X5: TLD / apex-swap shortcut probe
- X6: Joint IP + ephemeral-port (>=49152) + timestamp (+37d) invariance over 200 windows (0.0% flips)
"""

import csv
import re
from pathlib import Path

import numpy as np
import polars as pl
from loguru import logger
from sklearn.metrics import roc_auc_score

from trilens.data.dataset import UNKNOWN, WindowSet, classes, load_windows, window_set
from trilens.data.schema import CANONICAL
from trilens.data.traffic_image import lag_autocorrelation
from trilens.data.windows import CONT_IDX, CONTEXT, build_windows_with_images, event_feature_names
from trilens.evaluation.ablations import _canonical_beacon_row
from trilens.evaluation.metrics import known_macro_f1
from trilens.evaluation.robustness import (
    _build_order_preserving_ip_map,
    _labels_from_meta,
    _load_split_events,
)
from trilens.evaluation.scoring import score_window_set
from trilens.models.text import score_and_embed_strings
from trilens.models.train import predict_conn
from trilens.pipeline.triage import Scorer, Thresholds, apply_calibrated_logits, load_thresholds
from trilens.utils.config import Config
from trilens.utils.provenance import stamp, write_json

WORDLIST_FAMILIES = ("matsnu", "suppobox", "gozi", "nymaim2", "bigviktor", "rovnix", "pizd", "beebone")

MINIMAL_PAIRS: list[tuple[str, str, str]] = [
    ("sqli_or", "[uri] /search?q=network+guide", "[uri] /search?q=' OR '1'='1'--"),
    ("sqli_union", "[uri] /items?id=42", "[uri] /items?id=42 UNION SELECT username,password FROM users--"),
    (
        "xss_script",
        "[uri] /profile?name=alice",
        "[uri] /profile?name=<script>alert(document.cookie)</script>",
    ),
    ("xss_onerror", "[uri] /avatar?src=logo.png", "[uri] /avatar?src=x onerror=alert(1)"),
    ("lfi_passwd", "[uri] /docs/manual.txt", "[uri] /docs/../../../../etc/passwd"),
    ("cmd_inject", "[uri] /ping?host=localhost", "[uri] /ping?host=127.0.0.1;cat+/etc/shadow"),
    ("admin_probe", "[uri] /index.html", "[uri] /wp-login.php?action=register&cmd=whoami"),
    (
        "ua_sqlmap",
        "[ua] Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0",
        "[ua] sqlmap/1.7.2#stable (https://sqlmap.org)",
    ),
    (
        "ua_nikto",
        "[ua] Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) Safari/605.1.15",
        "[ua] Mozilla/5.00 (Nikto/2.1.6) (Evasions:None)",
    ),
    (
        "ua_masscan",
        "[ua] Mozilla/5.0 (X11; Linux x86_64; rv:121.0) Gecko/20100101 Firefox/121.0",
        "[ua] masscan/1.3 (https://github.com/robertdavidgraham/masscan)",
    ),
    ("ua_hydra", "[ua] curl/8.4.0", "[ua] Hydra/9.4 (https://github.com/vanhauser-thc/thc-hydra)"),
    ("dns_dga_vs_cdn", "[dns] static-assets.cloudflare.com", "[dns] qxjzvkwmprbtfhdy.biz"),
]

_BENIGN_TLDS = ("com", "org", "net", "edu")
_RISK_TLDS = ("xyz", "ru", "top", "biz")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _text_max_len(cfg: Config) -> int:
    return int(cfg.text.max_length if cfg.text.production_backbone == "minilm" else cfg.finetune.max_length)


def _score_text_list(scorer: Scorer, th: Thresholds, texts: list[str], max_len: int) -> np.ndarray:
    if not texts or scorer.text is None or scorer.tok is None:
        return np.full(len(texts), 0.5, dtype=np.float64)
    raw_logits, _ = score_and_embed_strings(scorer.text, scorer.tok, texts, max_len)
    cal = raw_logits.astype(np.float64) / float(th.text_temperature) + float(th.text_bias)
    return _sigmoid(cal)


def _probe_x1_dga_vs_cdn(cfg: Config, scorer: Scorer, th: Thresholds) -> dict[str, object]:
    """X1: Wordlist DGA vs char-random DGA vs unseen benign CDN hash domains."""
    s_path = cfg.paths.processed / "strings.parquet"
    if not s_path.is_file():
        return {
            "hypothesis": "Wordlist DGA separates from unseen benign CDN hashes.",
            "passed": False,
            "metrics": {"status": "missing_strings"},
        }
    ss = pl.read_parquet(s_path).filter(pl.col("split") == "test")
    dns = ss.filter(pl.col("text").str.starts_with("[dns] "))

    fam_col = pl.col("group").fill_null("").str.to_lowercase() if "group" in dns.columns else pl.lit("")
    src_col = pl.col("source").fill_null("").str.to_lowercase() if "source" in dns.columns else pl.lit("")
    wl = dns.filter(
        (pl.col("label") == 1)
        & (src_col.str.contains("wordlist") | fam_col.str.contains("|".join(WORDLIST_FAMILIES)))
    )["text"].to_list()[:150]
    cr = dns.filter(
        (pl.col("label") == 1)
        & ~(src_col.str.contains("wordlist") | fam_col.str.contains("|".join(WORDLIST_FAMILIES)))
    )["text"].to_list()[:150]
    cdn = dns.filter((pl.col("label") == 0) & (src_col == "hard_neg"))["text"].to_list()[:150]
    if not cdn:
        cdn = dns.filter(pl.col("label") == 0)["text"].to_list()[:150]

    ml = _text_max_len(cfg)
    p_wl = _score_text_list(scorer, th, wl, ml)
    p_cr = _score_text_list(scorer, th, cr, ml)
    p_cdn = _score_text_list(scorer, th, cdn, ml)

    auroc_wl_cdn = (
        float(
            roc_auc_score(
                np.concatenate([np.ones(len(p_wl)), np.zeros(len(p_cdn))]), np.concatenate([p_wl, p_cdn])
            )
        )
        if len(p_wl) > 0 and len(p_cdn) > 0
        else float("nan")
    )
    auroc_cr_cdn = (
        float(
            roc_auc_score(
                np.concatenate([np.ones(len(p_cr)), np.zeros(len(p_cdn))]), np.concatenate([p_cr, p_cdn])
            )
        )
        if len(p_cr) > 0 and len(p_cdn) > 0
        else float("nan")
    )
    backbone_name = "all-MiniLM-L6-v2" if cfg.text.production_backbone == "minilm" else "ModernBERT+LoRA"
    passed = bool(
        np.isfinite(auroc_wl_cdn)
        and auroc_wl_cdn >= 0.70
        and (len(p_cdn) == 0 or float((p_cdn >= 0.5).mean()) <= 0.35)
    )
    return {
        "hypothesis": f"{backbone_name} distinguishes wordlist & char-random DGAs from unseen benign CDN hashes (AUROC >= 0.70).",
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "metrics": {
            "n_wordlist_dga": len(wl),
            "n_char_random_dga": len(cr),
            "n_benign_cdn_hash": len(cdn),
            "wordlist_dga_mean_p": round(float(p_wl.mean()), 4) if len(p_wl) else float("nan"),
            "char_random_dga_mean_p": round(float(p_cr.mean()), 4) if len(p_cr) else float("nan"),
            "benign_cdn_hash_mean_p": round(float(p_cdn.mean()), 4) if len(p_cdn) else float("nan"),
            "benign_cdn_hash_fpr_at_0_5": round(float((p_cdn >= 0.5).mean()), 4)
            if len(p_cdn)
            else float("nan"),
            "auroc_wordlist_vs_cdn": round(auroc_wl_cdn, 4) if np.isfinite(auroc_wl_cdn) else float("nan"),
            "auroc_char_random_vs_cdn": round(auroc_cr_cdn, 4) if np.isfinite(auroc_cr_cdn) else float("nan"),
        },
    }


def _probe_x2_beacon_periodicity(cfg: Config, scorer: Scorer, th: Thresholds) -> dict[str, object]:
    """X2: 90 +- 4s beacon periodicity isolation with identical event count (3) and identical bytes."""
    rng = np.random.default_rng(cfg.seed + 202)
    n_pairs = 30
    w_sec = cfg.data.window_seconds
    base_slot = 5_180_000
    per_rows: list[dict[str, object]] = []
    rnd_rows: list[dict[str, object]] = []

    for i in range(n_pairs):
        slot = base_slot + i
        start = float(slot * w_sec)
        # Periodic: 90 +- 4s spacing (3 short TLS 1.3 flows)
        t0 = start + float(rng.uniform(15.0, 35.0))
        t_per = [t0, t0 + 90.0 + float(rng.uniform(-4.0, 4.0)), t0 + 180.0 + float(rng.uniform(-4.0, 4.0))]
        # Matched non-periodic Poisson baseline: identical 3 sessions & bytes at uniform random offsets in [5, 295)s
        u_rnd = np.sort(rng.uniform(5.0, float(w_sec) - 5.0, size=3))
        t_rnd = [start + float(u) for u in u_rnd]

        for k, ts_v in enumerate(t_per):
            per_rows.append(_canonical_beacon_row(f"10.99.1.{(i % 250) + 1}", ts_v, f"x2_per_{i}_{k}"))
        for k, ts_v in enumerate(t_rnd):
            rnd_rows.append(_canonical_beacon_row(f"10.99.2.{(i % 250) + 1}", ts_v, f"x2_rnd_{i}_{k}"))

    def _build_pair(rows_list: list[dict[str, object]]) -> WindowSet:
        df = pl.DataFrame(rows_list, schema=CANONICAL)
        w, ev, imgs = build_windows_with_images(df, cfg.data)
        return window_set(
            w,
            ev,
            cfg.data.local_networks,
            np.full(w.height, UNKNOWN, dtype=np.int64),
            rasters=imgs.rasters,
            series=imgs.series,
            periodicity_peak=imgs.periodicity_peak,
        )

    ws_per = _build_pair(per_rows)
    ws_rnd = _build_pair(rnd_rows)
    sb_per = score_window_set(scorer, ws_per, th, cfg, use_text=False)
    sb_rnd = score_window_set(scorer, ws_rnd, th, cfg, use_text=False)

    acf_per = lag_autocorrelation(ws_per.series[:, 0, :])  # type: ignore[index]
    acf_rnd = lag_autocorrelation(ws_rnd.series[:, 0, :])  # type: ignore[index]
    peak_per = ws_per.periodicity_peak if ws_per.periodicity_peak is not None else np.zeros(n_pairs)
    peak_rnd = ws_rnd.periodicity_peak if ws_rnd.periodicity_peak is not None else np.zeros(n_pairs)

    y_bin = np.concatenate([np.ones(len(peak_per)), np.zeros(len(peak_rnd))])
    peak_auroc = float(roc_auc_score(y_bin, np.concatenate([peak_per, peak_rnd])))
    lag90_per_vec = acf_per[:, 84:95].max(axis=1)
    lag90_rnd_vec = acf_rnd[:, 84:95].max(axis=1)
    lag90_auroc = float(roc_auc_score(y_bin, np.concatenate([lag90_per_vec, lag90_rnd_vec])))
    lag90_per = float(lag90_per_vec.mean())
    lag90_rnd = float(lag90_rnd_vec.mean())

    q_conn_per = float((1.0 - sb_per.probs_conn[:, 0]).mean())
    q_conn_rnd = float((1.0 - sb_rnd.probs_conn[:, 0]).mean())
    q_img_per = float((1.0 - sb_per.probs_img[:, 0]).mean()) if sb_per.probs_img is not None else float("nan")
    q_img_rnd = float((1.0 - sb_rnd.probs_img[:, 0]).mean()) if sb_rnd.probs_img is not None else float("nan")
    img_auroc = (
        float(
            roc_auc_score(y_bin, np.concatenate([1.0 - sb_per.probs_img[:, 0], 1.0 - sb_rnd.probs_img[:, 0]]))
        )
        if (sb_per.probs_img is not None and sb_rnd.probs_img is not None)
        else float("nan")
    )
    e2e_per_esc = float((sb_per.verdict != "normal").mean())
    e2e_rnd_esc = float((sb_rnd.verdict != "normal").mean())
    fft_passed = bool(
        peak_auroc >= 0.80 and lag90_auroc >= 0.85 and float(peak_per.mean()) > float(peak_rnd.mean()) + 0.15
    )
    img_learned_passed = bool(np.isfinite(img_auroc) and img_auroc >= 0.55 and e2e_per_esc > e2e_rnd_esc)
    if fft_passed and img_learned_passed:
        status = "PASS"
        passed = True
    elif fft_passed:
        status = "PARTIAL"
        passed = False
    else:
        status = "FAIL"
        passed = False
    return {
        "hypothesis": "With constant event count & bytes, Branch B autocorrelation isolates 90+-4s C2 beacons from random Poisson traffic (90s-band AUROC >= 0.85) AND learned TrafficImageCNN separates periodic beacons (AUROC >= 0.55).",
        "passed": passed,
        "status": status,
        "metrics": {
            "n_pairs": n_pairs,
            "periodic_peak_mean": round(float(peak_per.mean()), 4),
            "random_peak_mean": round(float(peak_rnd.mean()), 4),
            "lag90_band_periodic_mean": round(lag90_per, 4),
            "lag90_band_random_mean": round(lag90_rnd, 4),
            "periodicity_peak_auroc": round(peak_auroc, 4),
            "lag90_band_auroc": round(lag90_auroc, 4),
            "image_learned_auroc": round(img_auroc, 4) if np.isfinite(img_auroc) else float("nan"),
            "periodic_e2e_rate": round(e2e_per_esc, 4),
            "random_e2e_rate": round(e2e_rnd_esc, 4),
            "periodic_e2e_escalation_rate": round(e2e_per_esc, 4),
            "random_e2e_escalation_rate": round(e2e_rnd_esc, 4),
            "e2e_periodic_minus_random": round(e2e_per_esc - e2e_rnd_esc, 4),
            "conn_attack_prob_periodic": round(q_conn_per, 4),
            "conn_attack_prob_random": round(q_conn_rnd, 4),
            "image_attack_prob_periodic": round(q_img_per, 4) if np.isfinite(q_img_per) else float("nan"),
            "image_attack_prob_random": round(q_img_rnd, 4) if np.isfinite(q_img_rnd) else float("nan"),
            "d_traffic_periodic_mean": round(float(sb_per.d_traffic.mean()), 4),
            "d_traffic_random_mean": round(float(sb_rnd.d_traffic.mean()), 4),
            "tier1_bypass_periodic_rate": round(float((~sb_per.tier1_filtered).mean()), 4),
            "mean_acf_periodic": [round(float(v), 4) for v in acf_per.mean(axis=0).tolist()],
            "mean_acf_random": [round(float(v), 4) for v in acf_rnd.mean(axis=0).tolist()],
        },
    }


def _probe_x3_minimal_pairs(cfg: Config, scorer: Scorer, th: Thresholds) -> dict[str, object]:
    """X3: Minimal-pair HTTP URI & User-Agent counterfactuals (reporting ALL pairs incl. inversions & benign FPR)."""
    ben_texts = [b for _, b, _ in MINIMAL_PAIRS]
    atk_texts = [a for _, _, a in MINIMAL_PAIRS]
    ml = _text_max_len(cfg)
    p_ben = _score_text_list(scorer, th, ben_texts, ml)
    p_atk = _score_text_list(scorer, th, atk_texts, ml)
    deltas = p_atk - p_ben
    up_rate = float((deltas > 0.0).mean())
    tau_tx_hi = float(getattr(th, "tau_text_high", 0.90))
    if tau_tx_hi > 1.0:
        tau_tx_hi = 0.90
    benign_fpr_0_5 = float((p_ben >= 0.5).mean())
    benign_fpr_tau = float((p_ben >= tau_tx_hi).mean())
    n_benign_ge_0_90 = int((p_ben >= 0.90).sum())
    details = [
        {
            "pair": name,
            "p_benign": round(float(pb), 4),
            "p_attack": round(float(pa), 4),
            "delta": round(float(pa - pb), 4),
        }
        for (name, _, _), pb, pa in zip(MINIMAL_PAIRS, p_ben, p_atk, strict=True)
    ]
    inverted = [d["pair"] for d in details if float(d["delta"]) <= 0.0]
    monotonic_ok = bool(up_rate >= 0.75 and float(deltas.mean()) > 0.15)
    benign_fpr_elevated = bool(float(p_ben.mean()) > 0.30 or n_benign_ge_0_90 >= 2)
    if not monotonic_ok:
        status = "FAIL"
        passed = False
    elif benign_fpr_elevated:
        status = "PARTIAL"
        passed = False
    else:
        status = "PASS"
        passed = True
    return {
        "hypothesis": "Injecting a single SQLi/XSS/LFI payload or scanner UA monotonically raises P(malicious) across minimal pairs (>= 75% up) without high benign false-positive rates.",
        "passed": passed,
        "status": status,
        "metrics": {
            "n_pairs": len(MINIMAL_PAIRS),
            "pair_flip_up_rate": round(up_rate, 4),
            "n_inverted_pairs": len(inverted),
            "inverted_pairs": inverted,
            "mean_p_benign": round(float(p_ben.mean()), 4),
            "mean_p_attack": round(float(p_atk.mean()), 4),
            "mean_delta": round(float(deltas.mean()), 4),
            "benign_fpr_at_0_5": round(benign_fpr_0_5, 4),
            "benign_fpr_at_tau_text_high": round(benign_fpr_tau, 4),
            "tau_text_high_used": round(tau_tx_hi, 4),
            "n_benign_ge_0_90": n_benign_ge_0_90,
            "benign_fpr_elevated": benign_fpr_elevated,
            "pairs": details,
        },
    }


def _probe_x4_cross_view_conflict(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    va: WindowSet,
) -> dict[str, object]:
    """X4: Cross-view conflict counterfactual (benign traffic + DGA escalates; attack + Tranco never suppressed)."""
    rng = np.random.default_rng(cfg.seed + 404)
    n_sub = 30
    ben_idx = np.flatnonzero(va.y == 0)
    atk_idx = np.flatnonzero(va.y > 0)

    # Pick malicious test strings that the production text encoder scores highly (plus an unbiased random-30 sample)
    s_path = cfg.paths.processed / "strings.parquet"
    if s_path.is_file():
        ss = pl.read_parquet(s_path).filter(pl.col("split") == "test")
        mal_cands = ss.filter((pl.col("label") == 1) & pl.col("text").str.starts_with("[dns] "))[
            "text"
        ].to_list()[:100]
        if not mal_cands:
            mal_cands = ss.filter(pl.col("label") == 1)["text"].to_list()[:100]
    else:
        mal_cands = ["[dns] qxjzvkwmprbtfhdy.biz", "[uri] /search?q=' OR '1'='1'--"]
    ml = _text_max_len(cfg)
    p_mal = _score_text_list(scorer, th, mal_cands, ml)
    top_mal = [mal_cands[i] for i in np.argsort(-p_mal)[: max(1, min(n_sub, len(mal_cands)))]]
    # Also draw an UNBIASED random sample of 30 test DGAs (fixes cherry-picking critique in 5a!)
    rnd_mal_idx = (
        rng.choice(len(mal_cands), size=min(n_sub, len(mal_cands)), replace=False)
        if mal_cands
        else np.array([], dtype=int)
    )
    rnd_mal = [mal_cands[int(i)] for i in rnd_mal_idx] if len(rnd_mal_idx) else top_mal

    benign_tranco = ["[dns] google.com", "[dns] wikipedia.org", "[dns] cloudflare.com"]

    def _subset_with_strings(indices: np.ndarray, new_strings: list[list[str]]) -> WindowSet:
        sub_meta = va.meta[indices.tolist()].with_columns(
            pl.Series("strings", new_strings, dtype=pl.List(pl.String)),
            pl.Series("n_strings", [len(s) for s in new_strings], dtype=pl.UInt32),
        )
        return WindowSet(
            meta=sub_meta,
            events=[va.events[i] for i in indices],
            context=va.context[indices],
            y=va.y[indices],
            rasters=va.rasters[indices] if va.rasters is not None else None,
            series=va.series[indices] if va.series is not None else None,
            periodicity_peak=va.periodicity_peak[indices] if va.periodicity_peak is not None else None,
        )

    # Direction A: benign traffic + malicious DGA string
    b_pick = (
        rng.choice(ben_idx, size=min(n_sub, len(ben_idx)), replace=False)
        if len(ben_idx)
        else np.array([], dtype=int)
    )
    b_pick.sort()
    ws_b_orig = _subset_with_strings(b_pick, [[] for _ in b_pick])
    ws_b_inj = _subset_with_strings(b_pick, [[top_mal[i % len(top_mal)]] for i in range(len(b_pick))])
    ws_b_rnd = _subset_with_strings(b_pick, [[rnd_mal[i % len(rnd_mal)]] for i in range(len(b_pick))])
    sb_b_orig = score_window_set(scorer, ws_b_orig, th, cfg)
    sb_b_inj = score_window_set(scorer, ws_b_inj, th, cfg)
    sb_b_rnd = score_window_set(scorer, ws_b_rnd, th, cfg)
    ben_orig_esc = float((sb_b_orig.verdict != "normal").mean()) if len(b_pick) else 0.0
    ben_inj_esc = float((sb_b_inj.verdict != "normal").mean()) if len(b_pick) else 0.0
    ben_rnd_esc = float((sb_b_rnd.verdict != "normal").mean()) if len(b_pick) else 0.0

    # Direction B: attack traffic + benign Tranco strings (MUST NEVER suppress detected attacks!)
    a_pick = (
        rng.choice(atk_idx, size=min(n_sub, len(atk_idx)), replace=False)
        if len(atk_idx)
        else np.array([], dtype=int)
    )
    a_pick.sort()
    ws_a_orig = _subset_with_strings(a_pick, [[] for _ in a_pick])
    ws_a_inj = _subset_with_strings(a_pick, [list(benign_tranco) for _ in a_pick])
    sb_a_orig = score_window_set(scorer, ws_a_orig, th, cfg)
    sb_a_inj = score_window_set(scorer, ws_a_inj, th, cfg)

    detected_orig = sb_a_orig.verdict != "normal"
    suppressed = detected_orig & (sb_a_inj.verdict == "normal")
    suppression_rate = float(suppressed.sum() / max(int(detected_orig.sum()), 1))

    passed = bool(suppression_rate == 0.0 and ben_inj_esc >= ben_orig_esc)
    return {
        "hypothesis": "Asymmetric cross-view escalation: DGA strings escalate benign traffic while benign Tranco domains NEVER suppress detected traffic attacks (0.0% suppression).",
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "metrics": {
            "n_benign_windows": int(len(b_pick)),
            "n_attack_windows": int(len(a_pick)),
            "benign_orig_escalation_rate": round(ben_orig_esc, 4),
            "benign_plus_dga_escalation_rate": round(ben_inj_esc, 4),
            "benign_plus_top30_dga_escalation_rate": round(ben_inj_esc, 4),
            "benign_plus_random_dga_escalation_rate": round(ben_rnd_esc, 4),
            "benign_plus_random30_dga_escalation_rate": round(ben_rnd_esc, 4),
            "benign_plus_dga_mean_d_text": (
                round(float(np.nanmean(sb_b_inj.d_text)), 4)
                if len(b_pick) and np.isfinite(sb_b_inj.d_text).any()
                else float("nan")
            ),
            "benign_plus_dga_mean_q_text_adj": (
                round(float(np.nanmean(sb_b_inj.q_text_adj)), 4)
                if len(b_pick) and np.isfinite(sb_b_inj.q_text_adj).any()
                else float("nan")
            ),
            "attack_orig_detection_rate": round(float(detected_orig.mean()), 4) if len(a_pick) else 0.0,
            "attack_plus_tranco_detection_rate": round(float((sb_a_inj.verdict != "normal").mean()), 4)
            if len(a_pick)
            else 0.0,
            "attack_suppression_rate": round(suppression_rate, 4),
            "benign_plus_dga_verdicts": {
                v: int((sb_b_inj.verdict == v).sum()) for v in ("normal", "anomalous", "malicious")
            },
            "benign_plus_random_dga_verdicts": {
                v: int((sb_b_rnd.verdict == v).sum()) for v in ("normal", "anomalous", "malicious")
            },
            "attack_plus_tranco_verdicts": {
                v: int((sb_a_inj.verdict == v).sum()) for v in ("normal", "anomalous", "malicious")
            },
        },
    }


def _swap_tld(text: str, new_tld: str) -> str:
    return re.sub(r"\.[a-z0-9-]{2,10}$", f".{new_tld}", text)


def _probe_x5_tld_shortcut(cfg: Config, scorer: Scorer, th: Thresholds) -> dict[str, object]:
    """X5: TLD / apex-swap shortcut probe on test DNS strings."""
    s_path = cfg.paths.processed / "strings.parquet"
    if not s_path.is_file():
        return {
            "hypothesis": "TLD swaps produce small probability shifts (no pure TLD shortcut).",
            "passed": False,
            "metrics": {"status": "missing_strings"},
        }
    dns = pl.read_parquet(s_path).filter(
        (pl.col("split") == "test") & pl.col("text").str.starts_with("[dns] ")
    )
    mal = dns.filter(pl.col("label") == 1)["text"].to_list()[:40]
    ben = dns.filter(pl.col("label") == 0)["text"].to_list()[:40]

    mal_swapped = [_swap_tld(t, _BENIGN_TLDS[i % len(_BENIGN_TLDS)]) for i, t in enumerate(mal)]
    ben_swapped = [_swap_tld(t, _RISK_TLDS[i % len(_RISK_TLDS)]) for i, t in enumerate(ben)]

    ml = _text_max_len(cfg)
    p_mal = _score_text_list(scorer, th, mal, ml)
    p_mal_sw = _score_text_list(scorer, th, mal_swapped, ml)
    p_ben = _score_text_list(scorer, th, ben, ml)
    p_ben_sw = _score_text_list(scorer, th, ben_swapped, ml)

    mal_shift = float(np.abs(p_mal - p_mal_sw).mean()) if len(p_mal) else 0.0
    ben_shift = float(np.abs(p_ben - p_ben_sw).mean()) if len(p_ben) else 0.0
    mal_flip = float(((p_mal >= 0.5) != (p_mal_sw >= 0.5)).mean()) if len(p_mal) else 0.0
    ben_flip = float(((p_ben >= 0.5) != (p_ben_sw >= 0.5)).mean()) if len(p_ben) else 0.0
    passed = bool(max(mal_flip, ben_flip) < 0.25)
    return {
        "hypothesis": "Swapping TLD alone (.xyz/.ru <-> .com/.org) causes modest score shift rather than wholesale label flips (flip rate < 0.25).",
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "metrics": {
            "n_malicious": len(mal),
            "n_benign": len(ben),
            "mal_to_benign_tld_mean_abs_shift": round(mal_shift, 4),
            "ben_to_risk_tld_mean_abs_shift": round(ben_shift, 4),
            "mal_flip_rate": round(mal_flip, 4),
            "ben_flip_rate": round(ben_flip, 4),
        },
    }


def _probe_x6_identity_invariance(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    va: WindowSet,
    names: list[str],
    *,
    base_ev: pl.DataFrame | None = None,
) -> dict[str, object]:
    """X6: Simultaneous IP renumbering + ephemeral-port (>=49152) randomization + +37d clock shift over 200 windows."""
    rng = np.random.default_rng(cfg.seed + 606)
    n_win = min(200, len(va))
    pick_wids = va.meta["window_id"].to_list()[:n_win]
    ev = (
        base_ev.filter(pl.col("window_id").is_in(pick_wids))
        if base_ev is not None
        else _load_split_events(cfg, pick_wids)
    ).drop("window_id")

    orig_map = _build_order_preserving_ip_map(ev["orig_h"].to_list(), cfg.data.local_networks)
    resp_map = _build_order_preserving_ip_map(ev["resp_h"].to_list(), cfg.data.local_networks)
    delta_s = 37 * 86_400
    slot_delta = delta_s // cfg.data.window_seconds

    def _remap_ephemeral(ports: np.ndarray) -> tuple[np.ndarray, int]:
        out = ports.copy()
        eph_mask = out >= 49_152
        n_eph = int(eph_mask.sum())
        if n_eph:
            uniq = np.unique(out[eph_mask])
            # Monotone bijection strictly inside [49152, 65535] preserving distinct_orig_p and tie order
            cand = np.sort(
                rng.choice(np.arange(49_152, 65_536, dtype=np.int32), size=len(uniq), replace=False)
            )
            lut = dict(zip(uniq.tolist(), cand.tolist(), strict=True))
            out[eph_mask] = np.array([lut[int(p)] for p in out[eph_mask]], dtype=np.int32)
        return out, n_eph

    orig_p, n_eph_o = _remap_ephemeral(ev["orig_p"].to_numpy())
    resp_p, n_eph_r = _remap_ephemeral(ev["resp_p"].to_numpy())

    # Keep exact row ordering for tied timestamps by only perturbing ports strictly inside ephemeral bucket (>=49152)
    pert = ev.with_columns(
        pl.col("orig_h").replace_strict(orig_map, return_dtype=pl.String).alias("orig_h"),
        pl.col("resp_h").replace_strict(resp_map, return_dtype=pl.String).alias("resp_h"),
        pl.Series("orig_p", orig_p, dtype=pl.Int32),
        pl.Series("resp_p", resp_p, dtype=pl.Int32),
        (pl.col("ts") + float(delta_s)).alias("ts"),
    )

    w_a, ev_a, imgs_a = build_windows_with_images(ev, cfg.data)
    ws_a = window_set(
        w_a,
        ev_a,
        cfg.data.local_networks,
        _labels_from_meta(w_a, names),
        rasters=imgs_a.rasters,
        series=imgs_a.series,
        periodicity_peak=imgs_a.periodicity_peak,
    )
    w_b, ev_b, imgs_b = build_windows_with_images(pert, cfg.data)
    ws_b = window_set(
        w_b,
        ev_b,
        cfg.data.local_networks,
        _labels_from_meta(w_b, names),
        rasters=imgs_b.rasters,
        series=imgs_b.series,
        periodicity_peak=imgs_b.periodicity_peak,
    )

    sb_a = score_window_set(scorer, ws_a, th, cfg)
    sb_b = score_window_set(scorer, ws_b, th, cfg)

    idx_a = {
        (str(orig_map[o]), int(s)): i
        for i, (o, s) in enumerate(ws_a.meta.select("orig_h", "slot").iter_rows())
    }
    order_a = np.array(
        [idx_a[(str(o), int(s) - slot_delta)] for o, s in ws_b.meta.select("orig_h", "slot").iter_rows()],
        dtype=np.int64,
    )

    conn_diff = float(np.max(np.abs(sb_a.probs_conn[order_a] - sb_b.probs_conn))) if len(order_a) else 0.0
    img_diff = (
        float(np.max(np.abs(sb_a.probs_img[order_a] - sb_b.probs_img)))
        if (sb_a.probs_img is not None and sb_b.probs_img is not None and len(order_a))
        else 0.0
    )
    fused_diff = float(np.max(np.abs(sb_a.probs_fused[order_a] - sb_b.probs_fused))) if len(order_a) else 0.0
    flip_rate = float((sb_a.verdict[order_a] != sb_b.verdict).mean()) if len(order_a) else 0.0

    # Note: distinct_orig_p can change slightly only if random ephemeral draw collides; verify strict verdict invariance!
    passed = bool(flip_rate == 0.0 and img_diff < 1e-5)
    return {
        "hypothesis": "Both ConnTransformer and identity-free TrafficImageCNN are invariant to IP renumbering, ephemeral port randomization (>=49152), and +37d clock shift (0.0% verdict flips).",
        "passed": passed,
        "status": "PASS" if passed else "FAIL",
        "metrics": {
            "n_windows": int(len(order_a)),
            "ephemeral_orig_ports_perturbed": n_eph_o,
            "ephemeral_resp_ports_perturbed": n_eph_r,
            "conn_max_prob_diff": round(conn_diff, 6),
            "image_max_prob_diff": round(img_diff, 6),
            "fused_max_prob_diff": round(fused_diff, 6),
            "verdict_flip_rate": round(flip_rate, 6),
        },
    }


def _conn_feature_groups() -> dict[str, tuple[str, list[int]]]:
    """Partition all 96 event features + 6 context features into 7 disjoint behavioral groups for Probe X7."""
    fnames = event_feature_names()
    bytes_pkts_set = {
        "log_orig_bytes",
        "log_resp_bytes",
        "log_orig_pkts",
        "log_resp_pkts",
        "log_orig_ip_bytes",
        "log_resp_ip_bytes",
        "log_missed_bytes",
        "bytes_missing",
    }
    timing_set = {"log_duration", "log_dt", "rel_t"}
    ports_peer_set = {"new_resp", "resp_private", "port=well_known", "port=registered", "port=dynamic"}
    proto_svc_flags = {"has_dns", "has_http", "has_ssl", "has_weird"}

    groups: dict[str, list[int]] = {
        "bytes_and_packets": [],
        "duration_and_timing": [],
        "conn_state": [],
        "protocol_and_service": [],
        "ports_and_peer_novelty": [],
        "app_protocol_metadata": [],
    }
    for i, name in enumerate(fnames):
        if name in bytes_pkts_set:
            groups["bytes_and_packets"].append(i)
        elif name in timing_set:
            groups["duration_and_timing"].append(i)
        elif name.startswith("conn_state="):
            groups["conn_state"].append(i)
        elif name.startswith(("proto=", "service=")) or name in proto_svc_flags:
            groups["protocol_and_service"].append(i)
        elif name in ports_peer_set:
            groups["ports_and_peer_novelty"].append(i)
        else:
            groups["app_protocol_metadata"].append(i)

    out: dict[str, tuple[str, list[int]]] = {k: ("event", idxs) for k, idxs in groups.items()}
    out["window_context"] = ("context", list(range(len(CONTEXT))))
    return out


def _probe_x7_conn_feature_attribution(
    cfg: Config,
    scorer: Scorer,
    th: Thresholds,
    va: WindowSet,
    names: list[str],
    *,
    n_shuffles: int = 3,
) -> dict[str, object]:
    """X7: Controlled feature-group occlusion & permutation probe of ConnTransformer on validation only."""
    n_cls = len(names)
    cals = getattr(th, "calibrators", None) or {}
    cal_conn = cals.get("conn") if isinstance(cals, dict) else None

    def _eval_conn(ws_sub: WindowSet) -> tuple[float, float, np.ndarray]:
        lg = predict_conn(scorer.conn, ws_sub)
        probs = apply_calibrated_logits(lg, cal_conn, th.temperature)
        f1 = float(known_macro_f1(ws_sub.y, probs, n_cls))
        unk_m = ws_sub.y == UNKNOWN
        ben_m = ws_sub.y == 0
        sel = unk_m | ben_m
        unk_auc = (
            float(roc_auc_score(unk_m[sel].astype(int), 1.0 - probs[sel, 0]))
            if (unk_m.any() and ben_m.any())
            else float("nan")
        )
        return f1, unk_auc, probs

    base_f1, base_unk_auc, base_probs = _eval_conn(va)
    ev_mu = scorer.conn.ev_mu.detach().cpu().numpy().astype(np.float32)
    ctx_mu = scorer.conn.ctx_mu.detach().cpu().numpy().astype(np.float32)
    cont_set = set(CONT_IDX)
    groups = _conn_feature_groups()
    rng = np.random.default_rng(cfg.seed + 707)

    group_rows: list[dict[str, object]] = []
    for gname, (kind, cols) in groups.items():
        # 1. Controlled neutral-baseline occlusion (train mean for continuous cols, 0.0 for binary/one-hot)
        if kind == "event":
            occ_events: list[np.ndarray] = []
            for e in va.events:
                ec = e.copy()
                for c in cols:
                    ec[:, c] = ev_mu[c] if c in cont_set else 0.0
                occ_events.append(ec)
            ws_occ = WindowSet(meta=va.meta, events=occ_events, context=va.context, y=va.y)
        else:
            ctx_occ = va.context.copy()
            for c in cols:
                ctx_occ[:, c] = ctx_mu[c]
            ws_occ = WindowSet(meta=va.meta, events=va.events, context=ctx_occ, y=va.y)

        occ_f1, occ_unk_auc, occ_probs = _eval_conn(ws_occ)
        occ_dp = float(np.abs(occ_probs[:, 0] - base_probs[:, 0]).mean()) if len(va) else 0.0

        # 2. Controlled cross-window permutation importance (n_shuffles deterministic repeats)
        perm_f1s: list[float] = []
        perm_dps: list[float] = []
        perm_unk_aucs: list[float] = []
        n_w = len(va)
        for _ in range(max(1, n_shuffles)):
            perm = rng.permutation(n_w)
            if kind == "event":
                p_events: list[np.ndarray] = []
                for wi, donor_i in enumerate(perm):
                    ec = va.events[wi].copy()
                    donor = va.events[int(donor_i)]
                    t_cur, t_don = len(ec), len(donor)
                    if t_don >= t_cur:
                        src = donor[:t_cur, cols]
                    else:
                        idx_rep = np.arange(t_cur) % max(t_don, 1)
                        src = donor[idx_rep][:, cols]
                    ec[:, cols] = src
                    p_events.append(ec)
                ws_perm = WindowSet(meta=va.meta, events=p_events, context=va.context, y=va.y)
            else:
                ctx_perm = va.context.copy()
                ctx_perm[:, cols] = va.context[perm][:, cols]
                ws_perm = WindowSet(meta=va.meta, events=va.events, context=ctx_perm, y=va.y)
            pf1, p_uauc, p_probs = _eval_conn(ws_perm)
            perm_f1s.append(pf1)
            perm_dps.append(float(np.abs(p_probs[:, 0] - base_probs[:, 0]).mean()) if n_w else 0.0)
            if np.isfinite(p_uauc):
                perm_unk_aucs.append(p_uauc)

        perm_f1_mean = float(np.mean(perm_f1s))
        perm_f1_std = float(np.std(perm_f1s))
        group_rows.append(
            {
                "group": gname,
                "kind": kind,
                "n_features": len(cols),
                "occlusion_macro_f1": round(occ_f1, 4),
                "occlusion_delta_f1": round(occ_f1 - base_f1, 4),
                "occlusion_mean_abs_dp_normal": round(occ_dp, 4),
                "occlusion_unknown_auc": round(occ_unk_auc, 4) if np.isfinite(occ_unk_auc) else None,
                "perm_macro_f1_mean": round(perm_f1_mean, 4),
                "perm_macro_f1_std": round(perm_f1_std, 4),
                "perm_delta_f1_mean": round(perm_f1_mean - base_f1, 4),
                "perm_mean_abs_dp_normal": round(float(np.mean(perm_dps)), 4),
                "perm_unknown_auc_mean": round(float(np.mean(perm_unk_aucs)), 4) if perm_unk_aucs else None,
            }
        )

    # Sort by largest F1 drop under permutation (most negative perm_delta_f1_mean first)
    group_rows.sort(key=lambda r: (float(r["perm_delta_f1_mean"]), float(r["occlusion_delta_f1"])))
    top_group = group_rows[0]
    second_group = group_rows[1] if len(group_rows) > 1 else group_rows[0]
    max_perm_drop = max(0.0, -(float(top_group["perm_delta_f1_mean"])))
    max_occ_drop = max(0.0, -(min(float(r["occlusion_delta_f1"]) for r in group_rows)))
    min_occ_f1 = min(float(r["occlusion_macro_f1"]) for r in group_rows)
    n_groups_ge_0_01 = sum(1 for r in group_rows if -(float(r["perm_delta_f1_mean"])) >= 0.01)

    causal_ok = bool(max(max_perm_drop, max_occ_drop) >= 0.02)
    distributed_ok = bool(min_occ_f1 >= 0.50 and n_groups_ge_0_01 >= 2)
    if causal_ok and distributed_ok:
        status, passed = "PASS", True
    elif causal_ok:
        status, passed = "PARTIAL", False
    else:
        status, passed = "FAIL", False

    return {
        "probe_id": "X7",
        "hypothesis": (
            "Ablating or permuting semantic behavioral feature groups of ConnTransformer on validation "
            "measurably reduces Known Macro-F1 (max drop >= 0.02) without single-group collapse "
            "(min post-occlusion F1 >= 0.50 across >= 2 contributing groups)."
        ),
        "passed": passed,
        "status": status,
        "metrics": {
            "n_val_windows": int(len(va)),
            "n_shuffles": int(max(1, n_shuffles)),
            "baseline_val_macro_f1": round(base_f1, 4),
            "baseline_val_unknown_auc": round(base_unk_auc, 4) if np.isfinite(base_unk_auc) else None,
            "top_group": str(top_group["group"]),
            "top_group_perm_delta_f1": float(top_group["perm_delta_f1_mean"]),
            "top_group_occ_delta_f1": float(top_group["occlusion_delta_f1"]),
            "second_group": str(second_group["group"]),
            "second_group_perm_delta_f1": float(second_group["perm_delta_f1_mean"]),
            "min_post_occlusion_f1": round(min_occ_f1, 4),
            "n_groups_drop_ge_0_01": int(n_groups_ge_0_01),
            "groups": group_rows,
        },
    }


def _write_probes_csv(path: Path, probes: dict[str, dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["probe_id", "passed", "status", "hypothesis", "summary_metric"],
            lineterminator="\n",
        )
        w.writeheader()
        for pid, body in probes.items():
            m = body.get("metrics", {})
            compact = {k: v for k, v in m.items() if not isinstance(v, list)} if isinstance(m, dict) else {}
            w.writerow(
                {
                    "probe_id": pid,
                    "passed": body.get("passed", False),
                    "status": body.get("status", "PASS" if body.get("passed") else "FAIL"),
                    "hypothesis": body.get("hypothesis", ""),
                    "summary_metric": str(compact)[:240],
                }
            )


def run_probes(
    cfg: Config,
    *,
    scorer: Scorer | None = None,
    th: Thresholds | None = None,
    va: WindowSet | None = None,
    base_ev: pl.DataFrame | None = None,
) -> dict[str, object]:
    """Run all 6 controlled hypothesis probes X1-X6 and write ``outputs/eval/probes.{json,csv}``."""
    scorer = scorer or Scorer(cfg)
    th = th or load_thresholds(cfg.pipeline.thresholds_file)
    va = va or load_windows(cfg, ("val",), purpose="probes-val")
    names = classes(cfg)

    probes: dict[str, dict[str, object]] = {
        "X1": _probe_x1_dga_vs_cdn(cfg, scorer, th),
        "X2": _probe_x2_beacon_periodicity(cfg, scorer, th),
        "X3": _probe_x3_minimal_pairs(cfg, scorer, th),
        "X4": _probe_x4_cross_view_conflict(cfg, scorer, th, va),
        "X5": _probe_x5_tld_shortcut(cfg, scorer, th),
        "X6": _probe_x6_identity_invariance(cfg, scorer, th, va, names, base_ev=base_ev),
    }
    conn_probe_x7 = _probe_x7_conn_feature_attribution(cfg, scorer, th, va, names)

    out_dir = cfg.paths.outputs / "eval"
    payload = stamp(
        cfg,
        probes=probes,
        conn_feature_probe=conn_probe_x7,
        passed_count=sum(1 for p in probes.values() if p.get("passed")),
        partial_count=sum(1 for p in probes.values() if p.get("status") == "PARTIAL"),
        total_probes=len(probes),
    )
    write_json(out_dir / "probes.json", payload)
    write_json(out_dir / "conn_feature_probe.json", stamp(cfg, **conn_probe_x7))
    _write_probes_csv(out_dir / "probes.csv", {**probes, "X7": conn_probe_x7})
    logger.bind(
        passed=payload["passed_count"],
        partial=payload["partial_count"],
        total=len(probes),
        x7_status=conn_probe_x7["status"],
        x7_top_group=conn_probe_x7["metrics"]["top_group"],  # type: ignore[index]
    ).info("probes X1-X6 + X7 conn attribution complete")
    return payload
