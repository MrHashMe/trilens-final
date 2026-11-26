import csv
import json
import math

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn.functional as F
from conftest import needs_base, rows
from pydantic import ValidationError
from torch.nn.attention import SDPBackend, sdpa_kernel

from trilens.data.dataset import WindowSet, classes, collate
from trilens.data.ledger import Ledger, LedgerError
from trilens.data.traffic_image import (
    BUCKET_NAMES,
    RASTER_SHAPE,
    SERIES_SHAPE,
    build_traffic_images,
    compute_periodicity_peak,
    lag_autocorrelation,
    load_traffic_images,
    merge_traffic_image_batches,
    save_traffic_images,
)
from trilens.data.windows import (
    BIN_IDX,
    CONT_IDX,
    CONTEXT,
    LOG_DT_IDX,
    REL_T_IDX,
    build_windows_with_images,
    content_hashes,
    event_feature_names,
    featurise,
)
from trilens.models.conn import ConnTransformer
from trilens.models.fusion import DecoupledFusionModule, JointFusionAblation, assert_encoders_frozen
from trilens.models.image import TrafficImageCNN
from trilens.models.ood import DeepKNN, MahalanobisOOD, energy_score, msp_ood_score, stage1_concat_embeddings
from trilens.models.params import LIMIT_SCRATCH, check_limits, parameter_table
from trilens.models.ssl import (
    SWAWeightAverager,
    logit_adjusted_ce,
    pretrain_conn_mem,
    pretrain_image_masked_patch,
    supcon_loss,
)
from trilens.models.text import (
    MINILM_EMBED_DIM,
    MODULES_TO_SAVE,
    MiniLMTextClassifier,
    StringLRUCache,
    aggregate_window_text,
    load_tokenizer,
    score_and_embed_strings,
)
from trilens.models.tier1 import (
    Tier1MLP,
    detect_outbound_upload_nodns,
    extract_tier1_features,
    tier1_should_escalate,
)
from trilens.models.train import (
    train_conn,
    train_fusion,
    train_image,
    train_minilm_text,
    train_text,
    train_tier1,
)

N_F, N_C = len(event_feature_names()), len(CONTEXT)


def _model(cfg) -> ConnTransformer:
    torch.manual_seed(0)
    return ConnTransformer.from_config(
        cfg.scratch,
        N_F,
        N_C,
        1 + len(cfg.data.known_families),
        cfg.data.max_events,
    ).eval()


def _windows(n: int, rng: np.random.Generator) -> list[np.ndarray]:
    out = []
    for _ in range(n):
        t = int(rng.integers(2, 40))
        arr = np.zeros((t, N_F), dtype=np.float32)
        arr[:, list(CONT_IDX)] = rng.uniform(0.0, 3.0, size=(t, len(CONT_IDX))).astype(np.float32)
        arr[:, REL_T_IDX] = np.linspace(0.0, 0.95, t, dtype=np.float32)
        arr[:, list(BIN_IDX)] = rng.integers(0, 2, size=(t, len(BIN_IDX))).astype(np.float32)
        out.append(arr)
    return out


def _tmp_cfg(cfg, tmp_path, **sections):
    """cfg with every written artefact under tmp_path and per-section overrides."""
    paths = cfg.paths.model_copy(
        update={k: tmp_path / k for k in ("processed", "outputs", "checkpoints", "logs", "experiments")}
    )
    return cfg.model_copy(
        update={
            "paths": paths,
            **{s: getattr(cfg, s).model_copy(update=u) for s, u in sections.items()},
        }
    )


def test_feature_count_and_partitions():
    assert N_F == 96 and N_C == 6
    assert len(CONT_IDX) == 12 and len(BIN_IDX) == 84
    assert LOG_DT_IDX == 8 and REL_T_IDX == 11
    assert set(CONT_IDX) | set(BIN_IDX) == set(range(N_F))
    assert not (set(CONT_IDX) & set(BIN_IDX))
    assert len(BUCKET_NAMES) == 32


def test_pre_subsample_dt_rel_t_local_flags_and_sni(cfg):
    # 500 events spaced 0.5s apart -> subsampled to 256; true dt must remain 0.5s, NOT ~1.0s subsampling stride!
    t0 = 1_600_000_200.0
    df = rows(500, host="143.88.1.10", resp_h="143.88.2.20", t0=t0, step=0.5)
    df = df.with_columns(
        local_orig=pl.lit(True),
        local_resp=pl.lit(True),
        dns_query=pl.lit(None, pl.String),
        ssl_server_name=pl.lit("beacon-dga.example.net."),
        http_host=pl.lit("clinic.internal"),
        http_uri=pl.lit("/api/v1/login"),
        weird_name=pl.lit("bad_TCP_checksum"),
    )
    w, ev, imgs = build_windows_with_images(df, cfg.data)
    assert w.height == 1 and ev.height == cfg.data.max_events
    # True dt on events after row 0 must be 0.5s (not ~1.0s post-subsample stride).
    assert np.allclose(ev["dt"].to_numpy()[1:], 0.5, atol=1e-6)
    assert float(ev["rel_t"].min()) >= 0.0 and float(ev["rel_t"].max()) <= 1.0
    # local_resp=True keeps resp_private=1.0 even for non-RFC1918 campus IP 143.88.2.20!
    feats = featurise(ev, cfg.data.local_networks)
    resp_priv_idx = event_feature_names().index("resp_private")
    assert np.all(feats[:, resp_priv_idx] == 1.0)
    # TLS 1.3 SNI, http_host+http_uri, and weird_name are folded into window strings.
    strs = set(w["strings"][0].to_list())
    assert "[dns] beacon-dga.example.net" in strs
    assert "[uri] clinic.internal/api/v1/login" in strs
    assert "[weird] bad_TCP_checksum" in strs
    assert imgs.rasters.shape == (1, *RASTER_SHAPE) and imgs.series.shape == (1, *SERIES_SHAPE)


def test_content_and_full_content_hashes_capture_strings_and_images(cfg):
    df1 = rows(5, dns_query="a.example.com")
    df2 = rows(5, dns_query="b.example.com")
    w1, e1, im1 = build_windows_with_images(df1, cfg.data)
    w2, e2, im2 = build_windows_with_images(df2, cfg.data)
    h1 = content_hashes(
        w1,
        e1,
        featurise(e1, cfg.data.local_networks),
        dict(zip(im1.window_ids, im1.image_hashes, strict=True)),
    )
    h2 = content_hashes(
        w2,
        e2,
        featurise(e2, cfg.data.local_networks),
        dict(zip(im2.window_ids, im2.image_hashes, strict=True)),
    )
    assert h1["content_hash"][0] == h2["content_hash"][0]  # identical event/context features
    assert h1["full_content_hash"][0] != h2["full_content_hash"][0]  # strings differ!


def test_zero_variance_plus_1m_sigma_guard(cfg):
    """Spec §2.2: activating unseen zero-variance one-hots (service=ssh, http_status=5xx) never explodes."""
    m = _model(cfg)
    fnames = event_feature_names()
    ssh_idx = fnames.index("service=ssh")
    s5xx_idx = fnames.index("http_status=5xx")
    bm_idx = fnames.index("bytes_missing")

    rng = np.random.default_rng(7)
    tr_ev = _windows(40, rng)
    # Zero out ssh, 5xx, bytes_missing across 100% of training windows (zero variance!).
    for e in tr_ev:
        e[:, [ssh_idx, s5xx_idx, bm_idx]] = 0.0
    tr_ctx = rng.normal(size=(40, N_C)).astype(np.float32)
    m.fit_normaliser(tr_ev, tr_ctx, sd_floor=0.1)

    # Verify binary indices keep mu=0, sd=1 and continuous indices keep sd >= 0.1.
    assert np.all(m.ev_mu.numpy()[list(BIN_IDX)] == 0.0)
    assert np.all(m.ev_sd.numpy()[list(BIN_IDX)] == 1.0)
    assert np.all(m.ev_sd.numpy()[list(CONT_IDX)] >= 0.1 - 1e-6)
    assert np.all(m.sum_sd.numpy() >= 0.1 - 1e-6)

    base = tr_ev[0].copy()
    activated = base.copy()
    activated[:, [ssh_idx, s5xx_idx, bm_idx]] = 1.0
    x_base, pad, c = collate([base], tr_ctx[:1], cfg.data.max_events)
    x_act, _, _ = collate([activated], tr_ctx[:1], cfg.data.max_events)

    with torch.inference_mode():
        x_norm = m.normalize_events(x_act)
        assert float(x_norm.abs().max()) <= 10.0
        assert float(x_norm[:, :, list(BIN_IDX)].min()) >= 0.0
        assert float(x_norm[:, :, list(BIN_IDX)].max()) <= 1.0
        lg_base = m(x_base, pad, c)
        lg_act = m(x_act, pad, c)
    assert torch.isfinite(lg_act).all()
    assert float((lg_act - lg_base).abs().max()) < 5.0


def test_conn_forward_shapes_padding_and_augment_summary_sync(cfg):
    m, rng = _model(cfg), np.random.default_rng(0)
    ev, ctx = _windows(5, rng), rng.normal(size=(5, N_C)).astype(np.float32)
    x, pad, c = collate(ev, ctx, cfg.data.max_events)
    with torch.inference_mode():
        batch = m(x, pad, c)
        alone = torch.cat([m(*collate([e], ctx[i : i + 1], cfg.data.max_events)) for i, e in enumerate(ev)])
        emb = m.embed(x, pad, c)
        lg2, z2, p_sup = m.forward_with_embed(x, pad, c)
    assert batch.shape == (5, 1 + len(cfg.data.known_families))
    assert emb.shape == (5, cfg.scratch.d_model)
    assert p_sup.shape == (5, 128)
    torch.testing.assert_close(batch, alone, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batch, lg2, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(emb, z2, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(p_sup.norm(dim=-1), torch.ones(5), atol=1e-5, rtol=1e-5)

    # Verify on-the-fly summary recomputation changes when events are cropped.
    x_crop, pad_crop, _ = collate([ev[0][:2]], ctx[:1], cfg.data.max_events)
    x_full, pad_full, _ = collate([ev[0]], ctx[:1], cfg.data.max_events)
    with torch.inference_mode():
        s_crop = m._compute_normalized_summary(x_crop, pad_crop)
        s_full = m._compute_normalized_summary(x_full, pad_full)
    assert not torch.equal(s_crop, s_full)


def test_conn_save_load_exact(cfg, tmp_path):
    m, rng = _model(cfg), np.random.default_rng(1)
    m.fit_normaliser(_windows(10, rng), rng.normal(size=(10, N_C)).astype(np.float32))
    side = {
        "classes": ["normal", "scanning"],
        "features": event_feature_names(),
        "context": list(CONTEXT),
        "epoch": 1,
        "val_macro_f1": 0.5,
        "config_hash": "h",
    }
    with pytest.raises(ValidationError):
        m.save(tmp_path / "bad.safetensors", {**side, "note": "t"})
    m.save(tmp_path / "m.safetensors", side)
    m2, meta = ConnTransformer.load(tmp_path / "m.safetensors")
    x, pad, c = collate(_windows(3, rng), rng.normal(size=(3, N_C)).astype(np.float32), cfg.data.max_events)
    with torch.inference_mode():
        assert torch.equal(m(x, pad, c), m2(x, pad, c))
    assert meta.epoch == 1 and meta.arch["max_events"] == cfg.data.max_events


def test_traffic_image_dual_branch_shapes_save_load_and_x6_invariance(tmp_path):
    t0 = 1_600_000_200.0  # exact multiple of 300s (slot start)
    base = rows(40, host="192.168.1.10", resp_h="10.0.0.5", resp_p=55000, t0=t0 + 2.0, step=5.0)
    # X6 invariance: renumber IPs, randomize ephemeral ports (>= 49152), shift timestamps by +7 days!
    shifted = base.with_columns(
        orig_h=pl.lit("10.22.33.44"),
        resp_h=pl.lit("172.16.9.9"),
        resp_p=pl.Series(np.random.default_rng(99).integers(49152, 65535, size=base.height, dtype=np.int32)),
        ts=pl.col("ts") + 7 * 86400.0,
    )
    b1 = build_traffic_images(base)
    b2 = build_traffic_images(shifted)
    assert b1.rasters.shape == (1, 3, 60, 32) and b1.series.shape == (1, 2, 300)
    np.testing.assert_array_equal(b1.rasters, b2.rasters)
    np.testing.assert_array_equal(b1.series, b2.series)
    assert b1.image_hashes == b2.image_hashes

    # Save/load & merge roundtrip.
    merged = merge_traffic_image_batches([b1, b2])
    save_traffic_images(tmp_path / "imgs.npz", merged)
    reloaded = load_traffic_images(tmp_path / "imgs.npz", [b2.window_ids[0], b1.window_ids[0]])
    np.testing.assert_array_equal(reloaded.rasters[0], b2.rasters[0])

    # Dual-Branch TrafficImageCNN 2-channel STFT (B, 2, 60, 32), periodicity (B, 2, 150), asymmetry, and save/load.
    torch.manual_seed(0)
    net = TrafficImageCNN(n_classes=6).eval()
    r_t = torch.from_numpy(b1.rasters)
    s_t = torch.from_numpy(b1.series)
    with torch.inference_mode():
        stft = net.extract_stft(s_t)
        r_a, rfft_mag = net.extract_periodicity(s_t)
        asym = net.extract_asymmetry_summary(r_t, s_t)
        lg1, z1, p1 = net.forward_with_embed(r_t, s_t)
        lg2 = net(torch.from_numpy(b2.rasters), torch.from_numpy(b2.series))
    assert stft.shape == (1, 2, 60, 32)
    assert r_a.shape == (1, 2, 150) and rfft_mag.shape == (1, 2, 150)
    assert asym.shape == (1, 16)
    assert lg1.shape == (1, 6) and z1.shape == (1, 256) and p1.shape == (1, 128)
    assert torch.equal(lg1, lg2)  # X6: exact 0.0% flips!

    net.save(
        tmp_path / "img.safetensors",
        {"classes": ["normal", "scanning"], "epoch": 1, "val_macro_f1": 0.8, "config_hash": "h"},
    )
    net2, _ = TrafficImageCNN.load(tmp_path / "img.safetensors")
    with torch.inference_mode():
        assert torch.equal(lg1, net2(r_t, s_t))


def test_traffic_image_bytes_s_channel_live_grad_and_logit_shift():
    """v1.1 T2-6: perturbing ONLY series[:, 1, :] (bytes_s) MUST shift logits and yield finite non-zero gradients."""
    torch.manual_seed(42)
    net = TrafficImageCNN(n_classes=6).eval()
    rng = np.random.default_rng(7)
    raster = torch.from_numpy(rng.uniform(0.0, 0.5, size=(2, 3, 60, 32)).astype(np.float32))
    series_a = torch.from_numpy(rng.uniform(0.0, 1.0, size=(2, 2, 300)).astype(np.float32))
    series_b = series_a.clone()
    # Perturb ONLY channel 1 (bytes_s) with a sustained outbound exfiltration burst; channel 0 (count_s) unchanged!
    series_b[:, 1, 20:160] += 12.0

    with torch.inference_mode():
        lg_a = net(raster, series_a)
        lg_b = net(raster, series_b)
    diff = float((lg_b - lg_a).abs().max())
    assert diff > 1e-4, f"bytes_s channel appears dead (max logit diff={diff})"

    # Gradient flow through bytes_s must be finite and strictly non-zero.
    net.train()
    series_grad = series_b.clone().requires_grad_(True)
    logits = net(raster, series_grad)
    loss = logits.pow(2).sum()
    loss.backward()
    assert series_grad.grad is not None
    bytes_grad = series_grad.grad[:, 1, :]
    assert torch.isfinite(bytes_grad).all()
    assert float(bytes_grad.abs().sum()) > 0.0

    # Branch-A Ch1 outbound-vs-inbound byte-asymmetry pooling cleanly separates outbound exfil from inbound download!
    net.eval()
    raster_ben = raster.clone()
    raster_ben[:, 0, :, 30:32] = 0.0
    raster_ben[:, 1, :, 30:32] = 0.0  # routine benign traffic: no sustained >10KB byte burst
    raster_exfil = raster_ben.clone()
    raster_exfil[:, 0, :35, 31] = 0.08
    raster_exfil[:, 1, :35, 31] = 0.93  # sustained outbound >100KB asymmetry (U9/P3-like)
    raster_dl = raster_ben.clone()
    raster_dl[:, 0, :35, 31] = 0.08
    raster_dl[:, 1, :35, 31] = -0.93  # sustained inbound >100KB download (U2-like)
    with torch.inference_mode():
        lg_ben, z_ben, _ = net.forward_with_embed(raster_ben, series_a)
        lg_exfil, z_exfil, _ = net.forward_with_embed(raster_exfil, series_a)
        _, z_dl, _ = net.forward_with_embed(raster_dl, series_a)
    assert float((lg_exfil - lg_ben).abs().max()) > 1e-4
    cos_exfil = float(F.cosine_similarity(z_exfil, z_ben).mean())
    cos_dl = float(F.cosine_similarity(z_dl, z_ben).mean())
    assert cos_exfil < cos_dl - 0.10, (
        f"expected outbound exfil more separated from benign than inbound dl ({cos_exfil:.3f} vs {cos_dl:.3f})"
    )


def test_90s_beacon_autocorrelation_detection():
    """Spec §3.2 & §5.4: 90 +/- 4s periodic C2 beacons create strong peak at lag ~90 (> 0.35), while Poisson stays low."""
    slot_start = 1_600_000_200.0
    # 4 jittered beacon pulses (~90 +/- 4s spacing: 10, 97, 191, 279).
    beacon_times = [10.0, 97.0, 191.0, 279.0]
    beacon_df = pl.concat(
        [rows(1, host="192.168.1.55", t0=slot_start + t, service="ssl", resp_p=443) for t in beacon_times]
    )
    b_img = build_traffic_images(beacon_df)
    r_a = lag_autocorrelation(b_img.series[:, 0, :])
    peak_lag = 15 + int(r_a[0, 14:].argmax())
    assert 84 <= peak_lag <= 96
    assert float(b_img.periodicity_peak[0]) > 0.35

    # 100 random Poisson normal windows (n=100 events each): >= 90% must stay below 0.35.
    rng = np.random.default_rng(42)
    norm_series = np.zeros((100, 2, 300), dtype=np.float32)
    for i in range(100):
        ts = rng.integers(0, 300, size=100)
        cnt = np.bincount(ts, minlength=300)
        norm_series[i, 0] = np.log1p(cnt)
    norm_peaks = compute_periodicity_peak(norm_series)
    assert float((norm_peaks <= 0.35).mean()) >= 0.90


def test_anti_co_adaptation_stage1_invariance_and_fusion(cfg, tmp_path):
    """Spec §3.3: changing strings leaves Stage-1 conn & image bit-identical; Stage-2 requires frozen encoders."""
    m_conn = _model(cfg)
    m_img = TrafficImageCNN(n_classes=6).eval()

    # Unfrozen Stage-1 encoder must be rejected!
    with pytest.raises(RuntimeError, match="Anti-co-adaptation violation"):
        assert_encoders_frozen(m_conn)
    for mod in (m_conn, m_img):
        for p in mod.parameters():
            p.requires_grad_(False)
    assert_encoders_frozen(m_conn, m_img)

    # Perturbation invariance: changing strings leaves Stage-1 conn & image logits bit-identical.
    df_a = rows(8, dns_query="benign.example.com")
    df_b = rows(8, dns_query="qkdchxxxzn.com")
    w_a, e_a, im_a = build_windows_with_images(df_a, cfg.data)
    w_b, e_b, im_b = build_windows_with_images(df_b, cfg.data)
    xa, pada, ca = collate(
        [featurise(e_a, cfg.data.local_networks)],
        w_a.select(CONTEXT).to_numpy().astype(np.float32),
        cfg.data.max_events,
    )
    xb, padb, cb = collate(
        [featurise(e_b, cfg.data.local_networks)],
        w_b.select(CONTEXT).to_numpy().astype(np.float32),
        cfg.data.max_events,
    )
    with torch.inference_mode():
        assert torch.equal(m_conn(xa, pada, ca), m_conn(xb, padb, cb))
        assert torch.equal(
            m_img(torch.from_numpy(im_a.rasters), torch.from_numpy(im_a.series)),
            m_img(torch.from_numpy(im_b.rasters), torch.from_numpy(im_b.series)),
        )

    # Stage-2 DecoupledFusionModule (v1.1 default 384-d MiniLM) supports m=[1, 0, 1] + save/load roundtrip.
    torch.manual_seed(0)
    fus = DecoupledFusionModule(n_classes=6).eval()
    zc = torch.randn(4, 256)
    zt = torch.randn(4, MINILM_EMBED_DIM)
    zi = torch.randn(4, 256)
    pres = torch.tensor([[True, False, True], [True, True, True], [True, False, False], [True, True, False]])
    with torch.inference_mode():
        lg, zf = fus(zc, zt, zi, pres)
        # When text is absent (row 0), modifying zt must leave output bit-identical!
        zt2 = zt.clone()
        zt2[0] = torch.randn(MINILM_EMBED_DIM) * 100.0
        lg2, zf2 = fus(zc, zt2, zi, pres)
    assert lg.shape == (4, 6) and zf.shape == (4, 256)
    torch.testing.assert_close(zf.norm(dim=-1), torch.ones(4), atol=1e-5, rtol=1e-5)
    assert torch.equal(lg[0], lg2[0]) and torch.equal(zf[0], zf2[0])

    fus.save(
        tmp_path / "fus.safetensors",
        {"classes": classes(cfg), "epoch": 1, "val_macro_f1": 0.9, "config_hash": "h"},
    )
    fus2, _ = DecoupledFusionModule.load(tmp_path / "fus.safetensors")
    with torch.inference_mode():
        assert torch.equal(lg, fus2(zc, zt, zi, pres)[0])

    # Backward-compat 768-d ModernBERT comparator fusion still works cleanly when configured.
    fus_768 = DecoupledFusionModule(n_classes=6, d_text_raw=768).eval()
    with torch.inference_mode():
        lg768, _ = fus_768(zc, torch.randn(4, 768), zi, pres)
    assert lg768.shape == (4, 6)

    # Ablation A4 joint fusion module shape check (384-d MiniLM default).
    jf = JointFusionAblation(n_classes=6).eval()
    with torch.inference_mode():
        jlg, jpv = jf(zc, zt, zi, pres)
    assert jlg.shape == (4, 6) and jpv.shape == (4, 3, 6)


def test_tier1_mlp_and_hard_bypass_guard(tmp_path):
    rng = np.random.default_rng(0)
    ev = _windows(6, rng)
    ctx = rng.normal(size=(6, N_C)).astype(np.float32)
    peaks = np.array([0.1, 0.1, 0.42, 0.05, 0.05, 0.05], dtype=np.float32)
    feats = extract_tier1_features(ev, ctx, peaks)
    assert feats.shape == (6, 32)

    m = Tier1MLP().eval()
    m.set_normaliser(feats.mean(0), feats.std(0))
    with torch.inference_mode():
        out = m(torch.from_numpy(feats))
    assert out.shape == (6,) and torch.isfinite(out).all()
    m.save(tmp_path / "t1.safetensors", {"epoch": 1, "val_auroc": 0.95, "config_hash": "h"})
    m2, _ = Tier1MLP.load(tmp_path / "t1.safetensors")
    with torch.inference_mode():
        assert torch.equal(out, m2(torch.from_numpy(feats)))

    # Hard Bypass Guard: even with tier1 prob == 0.0, uncached string, periodicity_peak > 0.35, or
    # direct-IP outbound upload without DNS MUST escalate!
    probs = np.array([0.0, 0.0, 0.0, 0.0, 0.8, 0.0], dtype=np.float32)
    wstrs = [[], ["[dns] unseen-dga.xyz"], [], ["[dns] known-benign.com"], [], []]
    exfil_flag = np.array([False, False, False, False, False, True], dtype=bool)
    esc, trig = tier1_should_escalate(
        probs,
        gamma_t1=0.5,
        periodicity_peak=peaks,
        window_strings=wstrs,
        benign_string_cache={"[dns] known-benign.com"},
        outbound_upload_nodns=exfil_flag,
    )
    assert esc.tolist() == [False, True, True, False, True, True]
    assert trig.tolist() == [
        None,
        "uncached_string",
        "periodicity_peak",
        None,
        "tier1_score",
        "outbound_upload_nodns",
    ]

    # Verify detect_outbound_upload_nodns catches direct-IP 70MB exfil (U9/P3) while leaving normal HTTP downloads False.
    fnames = event_feature_names()
    exfil_ev = np.zeros((5, N_F), dtype=np.float32)
    exfil_ev[:, fnames.index("log_orig_bytes")] = float(np.log1p(14_000_000.0))
    exfil_ev[:, fnames.index("log_resp_bytes")] = float(np.log1p(2_000.0))
    exfil_ev[:, fnames.index("resp_private")] = 0.0
    exfil_ev[:, fnames.index("has_dns")] = 0.0
    benign_dl = np.zeros((5, N_F), dtype=np.float32)
    benign_dl[:, fnames.index("log_orig_bytes")] = float(np.log1p(2_000.0))
    benign_dl[:, fnames.index("log_resp_bytes")] = float(np.log1p(14_000_000.0))
    benign_dl[:, fnames.index("resp_private")] = 0.0
    benign_dl[:, fnames.index("has_dns")] = 1.0
    flags = detect_outbound_upload_nodns([benign_dl, exfil_ev])
    assert flags.tolist() == [False, True]


def test_dual_mode_deep_knn_and_ood_comparators(tmp_path):
    rng = np.random.default_rng(7)
    native = rng.normal(loc=0.0, scale=0.1, size=(50, 32)).astype(np.float32)
    native[:, 0] += 3.0  # native cluster
    dropped = rng.normal(loc=0.0, scale=0.1, size=(30, 32)).astype(np.float32)
    dropped[:, 1] += 3.0  # text-dropped cluster (shifted in embedding space)

    knn_single = DeepKNN(k=5, metric="cosine").fit(native)
    knn_dual = DeepKNN(k=5, metric="cosine").fit(native, dropped)
    q_dropped = np.zeros((1, 32), dtype=np.float32)
    q_dropped[0, 1] = 3.0
    q_ood = np.zeros((1, 32), dtype=np.float32)
    q_ood[0, 2] = 3.0

    # Dual-Mode bank prevents false OOD spike on text-dropped queries while catching true OOD!
    assert float(knn_dual.score(q_dropped)[0]) < 0.05
    assert float(knn_single.score(q_dropped)[0]) > 0.50
    assert float(knn_dual.score(q_ood)[0]) > 0.50

    knn_dual.save(tmp_path / "bank.npz")
    reloaded = DeepKNN.load(tmp_path / "bank.npz")
    np.testing.assert_allclose(knn_dual.score(q_ood), reloaded.score(q_ood), atol=1e-6)
    assert reloaded.space == "fused"

    # v1.1 Stage-1 [l2(z_conn) || l2(z_img)] DeepKNN: unit-norm 512-d concat, space persisted cleanly!
    zc = rng.normal(size=(20, 256)).astype(np.float32)
    zi = rng.normal(size=(20, 256)).astype(np.float32)
    s1 = stage1_concat_embeddings(zc, zi)
    assert s1.shape == (20, 512)
    np.testing.assert_allclose(np.linalg.norm(s1, axis=1), np.ones(20), atol=1e-5)
    knn_s1 = DeepKNN(k=5, metric="cosine", space="stage1_concat").fit(s1)
    knn_s1.save(tmp_path / "bank_s1.npz")
    reloaded_s1 = DeepKNN.load(tmp_path / "bank_s1.npz")
    assert reloaded_s1.space == "stage1_concat"
    np.testing.assert_allclose(knn_s1.score(s1[:3]), reloaded_s1.score(s1[:3]), atol=1e-6)
    # v1.2.0 sparse-window (n_events <= 2) zero-evidence image imputation prevents cross-view mismatch spikes!
    q_mismatch = stage1_concat_embeddings(zc[:1], -zi[:1])  # matching conn, opposite image
    d_dense = float(reloaded_s1.score(q_mismatch, n_events=np.array([10]))[0])
    d_sparse = float(reloaded_s1.score(q_mismatch, n_events=np.array([1]))[0])
    assert d_sparse < d_dense - 0.15

    # Energy, MSP, and Mahalanobis comparators.
    lg = np.array([[5.0, 0.0], [0.1, 0.0]], dtype=np.float32)
    assert energy_score(lg)[1] > energy_score(lg)[0]
    assert msp_ood_score(np.array([[0.9, 0.1], [0.5, 0.5]]))[1] > 0.4
    mah = MahalanobisOOD().fit(np.vstack([native, dropped]), np.array([0] * 50 + [1] * 30))
    assert float(mah.score(q_ood)[0]) > float(mah.score(q_dropped)[0])


def test_ssl_unlabelled_guard_losses_and_swa(cfg, tmp_path):
    small = _tmp_cfg(
        cfg, tmp_path, scratch={"d_model": 32, "n_layers": 1, "n_heads": 2, "ffn": 64, "batch_size": 4}
    )
    rng = np.random.default_rng(0)
    ev = _windows(8, rng)
    ctx = rng.normal(size=(8, N_C)).astype(np.float32)
    wids = [f"w{i}" for i in range(8)]
    led = Ledger(small.paths.outputs / "ledger.json", small.ledger)
    led.register("windows", wids)
    led.save()

    m = ConnTransformer.from_config(small.scratch, N_F, N_C, 6, small.data.max_events)
    m.fit_normaliser(ev, ctx)
    with pytest.raises(AssertionError, match="MUST strip labels"):
        pretrain_conn_mem(small, m, ev, ctx, wids, y=np.zeros(8), epochs=1)
    res = pretrain_conn_mem(
        small, m, ev, ctx, wids, y=None, epochs=1, out_path=tmp_path / "ssl_conn.safetensors"
    )
    assert math.isfinite(res["ssl_loss_last"]) and (tmp_path / "ssl_conn.safetensors").exists()

    im = TrafficImageCNN(n_classes=6)
    rasters = rng.random((8, 3, 60, 32), dtype=np.float32)
    with pytest.raises(AssertionError, match="MUST strip labels"):
        pretrain_image_masked_patch(small, im, rasters, wids, y=np.zeros(8), epochs=1)
    res_im = pretrain_image_masked_patch(small, im, rasters, wids, y=None, epochs=1)
    assert math.isfinite(res_im["ssl_loss_last"])

    # Logit-Adjusted CE forbids non-unit class_weights when tau_la > 0.
    logits = torch.randn(4, 3)
    y = torch.tensor([0, 1, 2, 0])
    lp = torch.log(torch.tensor([0.8, 0.1, 0.1]))
    with pytest.raises(ValueError, match="class_weights must be 1.0"):
        logit_adjusted_ce(logits, y, lp, tau_la=1.0, class_weights=torch.tensor([1.0, 5.0, 5.0]))
    assert torch.isfinite(logit_adjusted_ce(logits, y, lp, tau_la=1.0))
    assert float(supcon_loss(torch.randn(4, 16), y)) > 0.0
    assert float(supcon_loss(torch.randn(3, 16), torch.tensor([0, 1, 2]))) == 0.0

    # SWA averages parameters cleanly.
    lin = torch.nn.Linear(2, 2, bias=False)
    swa = SWAWeightAverager(lin)
    with torch.no_grad():
        lin.weight.fill_(1.0)
        swa.update(lin)
        lin.weight.fill_(3.0)
        swa.update(lin)
    swa.apply_to(lin)
    torch.testing.assert_close(lin.weight, torch.full((2, 2), 2.0))


def test_text_lru_cache_and_length_penalized_aggregation():
    assert MODULES_TO_SAVE == ["head"]
    cache = StringLRUCache(maxsize=2)
    e1, e2, e3 = np.ones(8, np.float32), np.full(8, 2.0, np.float32), np.full(8, 3.0, np.float32)
    assert cache.get("a") is None and cache.misses == 1
    cache.put("a", 1.0, e1)
    cache.put("b", 2.0, e2)
    assert cache.get("a") is not None and cache.hits == 1
    cache.put("c", 3.0, e3)  # evicts LRU key "b"
    assert "a" in cache and "c" in cache and "b" not in cache

    # Length-penalized aggregation: beta > 0 reduces score when more benign strings are present.
    q1, l1, z1 = aggregate_window_text(np.array([0.0]), np.ones((1, 8), np.float32), beta=0.5, embed_dim=8)
    q10, l10, z10 = aggregate_window_text(np.zeros(10), np.ones((10, 8), np.float32), beta=0.5, embed_dim=8)
    assert l10 < l1 and q10 < q1
    np.testing.assert_allclose(z1, np.ones(8), atol=1e-6)
    np.testing.assert_allclose(z10, np.ones(8), atol=1e-6)
    q0, l0, z0 = aggregate_window_text(np.zeros(0), np.zeros((0, 8), np.float32), embed_dim=8)
    assert math.isnan(q0) and math.isnan(l0) and np.all(z0 == 0.0)


def test_parameter_limits_aggregate_and_instantiated(cfg):
    t = parameter_table(cfg, include_pretrained=False)
    assert check_limits(t) == []
    assert t.height == 4
    assert all(src == "instantiated" for src in t["count_source"].to_list())
    scratch_sum = int(t.filter(pl.col("kind") == "scratch")["params"].sum())
    assert 4_000_000 < scratch_sum < LIMIT_SCRATCH

    # Aggregate scratch check catches 4 models x 15M = 60M > 50M even though each model < 50M!
    agg_over = t.with_columns(params=pl.lit(15_000_000, dtype=pl.Int64))
    assert any("aggregate scratch" in p for p in check_limits(agg_over))
    # Published-only rows and stubs are rejected.
    pub = t.with_columns(count_source=pl.lit("published"))
    assert any("count_source" in p for p in check_limits(pub))
    stub = t.with_columns(status=pl.lit("stub (final stage)"))
    assert any("stub" in p for p in check_limits(stub))


@needs_base
def test_parameter_limits_with_pretrained(cfg):
    t = parameter_table(cfg, include_pretrained=True)
    assert check_limits(t) == []
    assert t.height == 6
    assert all(src == "instantiated" for src in t["count_source"].to_list())
    prod = t.filter(t["kind"] == "pretrained+fine-tuned").row(0, named=True)
    assert prod["params"] < 200_000_000 and 0 < prod["trainable"] < prod["params"]
    if cfg.text.production_backbone == "minilm":
        assert prod["params"] < 30_000_000
    else:
        assert prod["trainable"] < 0.02 * prod["params"]


def test_trainers_smoke_and_enforce_ledger(cfg, tmp_path, monkeypatch):
    rng, n = np.random.default_rng(0), 12
    rasters_map = {
        "train": rng.random((n, 3, 60, 32), dtype=np.float32),
        "val": rng.random((n, 3, 60, 32), dtype=np.float32),
    }
    series_map = {
        "train": rng.random((n, 2, 300), dtype=np.float32),
        "val": rng.random((n, 2, 300), dtype=np.float32),
    }

    def synthetic(c, splits, purpose):
        sp = splits[0]
        wids = [f"{sp}{i:02d}" for i in range(n)]
        return WindowSet(
            meta=pl.DataFrame(
                {
                    "window_id": wids,
                    "strings": [[] for _ in range(n)],
                    "periodicity_peak": np.zeros(n, dtype=np.float32),
                }
            ),
            events=_windows(n, rng),
            context=rng.normal(size=(n, N_C)).astype(np.float32),
            y=np.arange(n, dtype=np.int64) % len(classes(cfg)),
        )

    def fake_images(c, ws):
        sp = "train" if ws.meta["window_id"][0].startswith("train") else "val"
        return rasters_map[sp], series_map[sp], np.zeros(len(ws), dtype=np.float32)

    monkeypatch.setattr("trilens.models.train.load_windows", synthetic)
    monkeypatch.setattr("trilens.models.train._load_images_for_ws", fake_images)

    small = _tmp_cfg(
        cfg,
        tmp_path,
        scratch={
            "d_model": 32,
            "n_layers": 1,
            "n_heads": 2,
            "ffn": 64,
            "batch_size": 4,
            "warmup_frac": 0.2,
            "grad_clip": 0.5,
            "min_epochs": 2,
        },
        traffic_image={"d_embed": 32, "batch_size": 4},
        fusion={"d_model": 32, "n_layers": 1, "n_heads": 2, "ffn": 64, "batch_size": 4, "knn_k": 3},
        tier1={"batch_size": 4},
    )

    # Without ledger registration, EVERY supervised trainer must refuse before step 0!
    with pytest.raises(LedgerError):
        train_tier1(small, epochs=1)
    with pytest.raises(LedgerError):
        train_conn(small, epochs=1)
    with pytest.raises(LedgerError):
        train_image(small, epochs=1)

    led = Ledger(small.paths.outputs / "ledger.json", small.ledger)
    led.register("windows", [f"train{i:02d}" for i in range(n)])
    led.save()

    t1_path = train_tier1(small, epochs=2, seed=7)
    conn_path = train_conn(small, epochs=2, seed=7)
    img_path = train_image(small, epochs=2, seed=7)
    fus_path = train_fusion(
        small,
        epochs=2,
        seed=7,
        z_text_tr=np.zeros((n, MINILM_EMBED_DIM), dtype=np.float32),
        z_text_va=np.zeros((n, MINILM_EMBED_DIM), dtype=np.float32),
        has_text_tr=np.array([i % 2 == 0 for i in range(n)]),
        has_text_va=np.array([i % 2 == 0 for i in range(n)]),
    )
    assert t1_path.exists() and conn_path.exists() and img_path.exists() and fus_path.exists()
    with (small.paths.outputs / "training" / "conn_epochs.csv").open(encoding="utf-8") as fh:
        ep_rows = list(csv.DictReader(fh))
    assert [r["epoch"] for r in ep_rows] == ["1", "2"]
    assert all(math.isfinite(float(r["val_selection_score"])) for r in ep_rows)
    # Offline pure-Python wandb export JSONL was written!
    jsonl = (small.paths.experiments / "wandb_export" / "runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(jsonl) >= 4


def test_collate_truncates_and_masks(cfg):
    e = [np.ones((cfg.data.max_events + 10, N_F), np.float32), np.ones((2, N_F), np.float32)]
    x, pad, _ = collate(e, np.zeros((2, N_C), np.float32), cfg.data.max_events)
    assert x.shape[1] == cfg.data.max_events and pad[1, 2:].all() and not pad[1, :2].any()


def test_sdpa_matches_math_backend_with_openmp_loaded():
    from sklearn.ensemble import HistGradientBoostingClassifier

    HistGradientBoostingClassifier(max_iter=3).fit(np.random.rand(200, 3), np.random.randint(0, 2, 200))
    torch.manual_seed(0)
    q, k, v = (torch.randn(4, 8, 64, 32) for _ in range(3))
    mask = torch.rand(4, 1, 64, 64) > 0.1
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    with sdpa_kernel(SDPBackend.MATH):
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert not out.isnan().any()
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


GOLDEN = {
    "[dns] qkdchxxxzn.com": [50281, 60, 69, 2224, 62, 2805, 76, 69, 348, 25887, 27509, 15, 681, 50282],
    "[ua] sqlmap/1.8#stable": [50281, 60, 5738, 62, 21512, 4251, 16, 18, 15, 25, 4, 11351, 50282],
}


@needs_base
def test_tokenizer_golden(cfg):
    from trilens.models.text import load_tokenizer

    tok = load_tokenizer(cfg.finetune.base_dir)
    for text, ids in GOLDEN.items():
        assert tok(text)["input_ids"] == ids


@needs_base
def test_lora_adapter_roundtrip_posix_and_no_dup_classifier(cfg, tmp_path):
    from trilens.models.text import build_lora, load_lora, load_tokenizer, save_lora, score_and_embed_strings

    torch.manual_seed(0)
    tok, m = load_tokenizer(cfg.finetune.base_dir), build_lora(cfg.finetune).eval()
    texts = ["[dns] example.com", "[uri] /dvwa/vulnerabilities/sqli/?id=1%27+or+1%3D1"]
    lg, emb = score_and_embed_strings(m, tok, texts, max_length=32)
    assert lg.shape == (2,) and emb.shape == (2, 768)

    save_lora(m, tmp_path)
    acfg = json.loads((tmp_path / "adapter_config.json").read_text(encoding="utf-8"))
    assert "\\" not in acfg["base_model_name_or_path"]
    assert len(acfg["modules_to_save"]) == len(set(acfg["modules_to_save"]))

    m2 = load_lora(cfg.finetune, tmp_path)
    lg2, emb2 = score_and_embed_strings(m2, tok, texts, max_length=32)
    np.testing.assert_allclose(lg, lg2, atol=1e-5)
    np.testing.assert_allclose(emb, emb2, atol=1e-5)


@needs_base
def test_lora_load_rejects_wrong_adapter(cfg, tmp_path):
    from safetensors.torch import save_file

    from trilens.models.text import load_lora

    save_file({"bogus.weight": torch.zeros(1)}, str(tmp_path / "adapter_model.safetensors"))
    with pytest.raises(RuntimeError, match="adapter keys mismatch"):
        load_lora(cfg.finetune, tmp_path)


@needs_base
def test_lora_training_uses_ledger_and_posix_config(cfg, tmp_path):
    texts = ["[dns] example.com", "[dns] qkdchxxxzn.com", "[ua] Mozilla/5.0", "[ua] sqlmap/1.8#stable"] * 3
    small = _tmp_cfg(
        cfg,
        tmp_path,
        finetune={
            "batch_size": 4,
            "epochs": 1,
            "weight_decay": 0.02,
            "warmup_frac": 0.2,
            "grad_clip": 0.5,
            "evals_per_epoch": 1,
        },
    )
    small.paths.processed.mkdir()
    pl.DataFrame(
        {
            "id": [f"s{i:02d}" for i in range(12)],
            "split": ["train"] * 8 + ["val"] * 4,
            "text": texts,
            "label": [0, 1] * 6,
        }
    ).write_parquet(small.paths.processed / "strings.parquet")
    with pytest.raises(LedgerError):
        train_text(small, backbone="modernbert")
    led = Ledger(small.paths.outputs / "ledger.json", small.ledger)
    led.register("strings", [f"s{i:02d}" for i in range(8)])
    led.save()
    released = train_text(small, backbone="modernbert")
    assert (released / "adapter_model.safetensors").exists()
    acfg = json.loads((released / "adapter_config.json").read_text(encoding="utf-8"))
    assert "\\" not in acfg["base_model_name_or_path"]


def test_eff5_minilm_text_enforces_shared_strings_ledger(cfg, tmp_path):
    if not (cfg.retrieval.model_dir / "model.safetensors").exists():
        pytest.skip("all-MiniLM-L6-v2 weights absent")
    texts = ["[dns] example.com", "[dns] qkdchxxxzn.com", "[ua] Mozilla/5.0", "[ua] sqlmap/1.8#stable"] * 3
    small = _tmp_cfg(
        cfg,
        tmp_path,
        text={"batch_size": 4, "epochs": 1, "evals_per_epoch": 1, "max_length": 32},
    )
    small.paths.processed.mkdir()
    pl.DataFrame(
        {
            "id": [f"s{i:02d}" for i in range(12)],
            "split": ["train"] * 8 + ["val"] * 4,
            "text": texts,
            "label": [0, 1] * 6,
        }
    ).write_parquet(small.paths.processed / "strings.parquet")
    with pytest.raises(LedgerError):
        train_text(small)
    led = Ledger(small.paths.outputs / "ledger.json", small.ledger)
    led.register("strings", [f"s{i:02d}" for i in range(8)])
    led.save()
    # Default train_text routes to MiniLM production release (384-d) and writes safetensors + sidecar!
    ckpt = train_text(small)
    assert ckpt.exists() and ckpt.suffix == ".safetensors"
    assert (small.paths.checkpoints / "release" / "text").is_dir()
    m, meta = MiniLMTextClassifier.load_with_meta(small.text.model_dir, ckpt)
    assert meta.embed_dim == MINILM_EMBED_DIM and meta.backbone == "minilm"
    tok = load_tokenizer(small.text.model_dir)
    lg, emb = score_and_embed_strings(m, tok, texts[:2], max_length=32)
    assert lg.shape == (2,) and emb.shape == (2, MINILM_EMBED_DIM)
    # Explicit train_minilm_text helper with custom out_path also works cleanly.
    out_custom = train_minilm_text(
        small, epochs=1, max_length=32, release=False, out_path=tmp_path / "custom.safetensors"
    )
    assert out_custom.exists()


def test_r2_force_local_nets_hostbits_and_blind_uwf_preservation(cfg):
    """R2-C2 & R2-H7: force_local_nets overrides stock zeek -r local_orig=F; hostbits accepted; blind UWF preserved."""
    from trilens.data.windows import build_windows, local_hosts

    # 1. Host-bit CIDR tolerance (R2-H7)
    assert local_hosts(pl.Series(["192.168.1.50", "8.8.8.8"]), ["192.168.1.50/24"]) == ["192.168.1.50"]

    # 2. Stock zeek -r capture (all local_orig=False, local_resp=False)
    stock = rows(6, host="192.168.1.50").with_columns(
        resp_h=pl.lit("192.168.1.10"),
        local_orig=pl.lit(False),
        local_resp=pl.lit(False),
    )
    # Default fallback activates when ALL non-null local_orig are False
    w_fb, _ = build_windows(stock, cfg.data)
    assert w_fb.height == 1 and w_fb["orig_h"].to_list() == ["192.168.1.50"]

    # force_local_nets=True overrides both local_orig AND local_resp using explicit host-bit CIDR
    custom_cfg = cfg.data.model_copy(update={"local_networks": ["192.168.1.50/24"]})
    w_f, ev_f, _ = build_windows_with_images(stock, custom_cfg, force_local_nets=True)
    assert w_f.height == 1
    assert ev_f["local_orig"].all() and ev_f["local_resp"].all()
    feats = featurise(ev_f, custom_cfg.local_networks, force_local_nets=True)
    rp_idx = event_feature_names().index("resp_private")
    assert float(feats[:, rp_idx].mean()) == 1.0

    # 3. Blind UWF preservation: when >=1 row has local_orig=True, force_local_nets=False keeps ONLY local_orig=True!
    mixed = pl.concat(
        [
            rows(4, host="172.28.128.3").with_columns(local_orig=pl.lit(True)),
            rows(4, host="192.168.1.50").with_columns(local_orig=pl.lit(False)),
        ]
    )
    w_blind, _ = build_windows(mixed, cfg.data, force_local_nets=False)
    assert w_blind["orig_h"].to_list() == ["172.28.128.3"]
    # While force_local_nets=True selects by CIDR overriding local_orig=F
    w_over, _ = build_windows(mixed, custom_cfg, force_local_nets=True)
    assert w_over["orig_h"].to_list() == ["192.168.1.50"]


def test_r2_dns_root_dot_skipped_and_display_sanitizer_hash_invariant(cfg):
    """R2-M6 & R2-L2: DNS root '.' / empty SNI never emits bare '[dns] '; display sanitizer does not alter hashes."""
    from trilens.data.windows import content_hashes, sanitize_display_string

    df_root = rows(4, dns_query=".").with_columns(
        ssl_server_name=pl.lit("."),
        http_uri=pl.lit(None, dtype=pl.String),
        http_user_agent=pl.lit(None, dtype=pl.String),
        ssl_subject=pl.lit(None, dtype=pl.String),
    )
    w_root, _, _ = build_windows_with_images(df_root, cfg.data)
    assert w_root["n_strings"].to_list() == [0]
    assert w_root["strings"].to_list() == [[]]

    # Display sanitizer strips control chars & bounds length without mutating model content_hashes
    dirty_uri = "/download?file=../../etc/passwd\x00.png" + ("A" * 400)
    sanitized = sanitize_display_string(dirty_uri, max_len=64)
    assert "\x00" not in sanitized and len(sanitized) <= 64 and sanitized.endswith("...")

    df_norm = rows(4, dns_query="example.com.").with_columns(
        http_uri=pl.lit(None, dtype=pl.String),
        http_user_agent=pl.lit(None, dtype=pl.String),
        ssl_subject=pl.lit(None, dtype=pl.String),
    )
    w1, e1, im1 = build_windows_with_images(df_norm, cfg.data)
    assert w1["strings"].to_list() == [["[dns] example.com"]]
    f1 = featurise(e1, cfg.data.local_networks)
    h1 = content_hashes(w1, e1, f1, dict(zip(im1.window_ids, im1.image_hashes, strict=True)))
    assert h1.height == 1 and len(h1["full_content_hash"][0]) == 24
