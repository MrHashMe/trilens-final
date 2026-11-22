import csv
import math

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn.functional as F
from conftest import needs_base, needs_data
from pydantic import ValidationError
from torch.nn.attention import SDPBackend, sdpa_kernel

from trilens.data.dataset import WindowSet, classes, collate, load_windows
from trilens.data.ledger import Ledger
from trilens.data.windows import CONTEXT, event_feature_names
from trilens.models.conn import ConnTransformer
from trilens.models.params import LIMIT_SCRATCH, check_limits, parameter_table
from trilens.models.stubs import EdgeGNN, FusionHead, Tier1MLP
from trilens.models.train import train_conn, train_text
from trilens.utils.provenance import ReleaseManifest

N_F, N_C = len(event_feature_names()), len(CONTEXT)


def _model(cfg) -> ConnTransformer:
    torch.manual_seed(0)
    return ConnTransformer.from_config(cfg.scratch, N_F, N_C, 1 + len(cfg.data.known_families),
                                       cfg.data.max_events).eval()


def _windows(n: int, rng: np.random.Generator) -> list[np.ndarray]:
    return [rng.normal(size=(int(rng.integers(1, 40)), N_F)).astype(np.float32) for _ in range(n)]


def test_feature_count_matches_contract():
    assert N_F == 95 and N_C == 6


def test_conn_forward_shapes_and_padding_invariance(cfg):
    m, rng = _model(cfg), np.random.default_rng(0)
    ev, ctx = _windows(5, rng), rng.normal(size=(5, N_C)).astype(np.float32)
    x, pad, c = collate(ev, ctx, cfg.data.max_events)
    with torch.inference_mode():
        batch = m(x, pad, c)
        alone = torch.cat([m(*collate([e], ctx[i: i + 1], cfg.data.max_events)) for i, e in enumerate(ev)])
        emb = m.embed(x, pad, c)
    assert batch.shape == (5, 1 + len(cfg.data.known_families)) and emb.shape == (5, 2 * cfg.scratch.d_model)
    torch.testing.assert_close(batch, alone, atol=1e-5, rtol=1e-5)  # padding never changes a window's score


def test_conn_save_load_exact(cfg, tmp_path):
    m, rng = _model(cfg), np.random.default_rng(1)
    m.set_normaliser(*(rng.random(N_F) for _ in range(2)), *(rng.random(N_C) for _ in range(2)))
    side = {"classes": ["normal", "scanning"], "features": event_feature_names(), "context": list(CONTEXT),
            "epoch": 1, "val_macro_f1": 0.5, "config_hash": "h"}
    with pytest.raises(ValidationError):
        m.save(tmp_path / "bad.safetensors", {**side, "note": "t"})  # the sidecar is a strict contract
    m.save(tmp_path / "m.safetensors", side)
    m2, meta = ConnTransformer.load(tmp_path / "m.safetensors")
    x, pad, c = collate(_windows(3, rng), rng.normal(size=(3, N_C)).astype(np.float32), cfg.data.max_events)
    with torch.inference_mode():
        assert torch.equal(m(x, pad, c), m2(x, pad, c))
    assert meta.epoch == 1 and meta.arch["max_events"] == cfg.data.max_events


@needs_data
def test_release_normaliser_is_the_train_statistics(cfg):
    rel = cfg.paths.checkpoints / "release"
    manifest = ReleaseManifest.model_validate_json((rel / "manifest.json").read_text(encoding="utf-8"))
    m, _ = ConnTransformer.load(rel / next(f.file for f in manifest.conn.files if f.file.endswith(".safetensors")))
    tr = load_windows(cfg, ("train",), purpose="normaliser check")  # train split only, as train_conn fits it
    ev = np.concatenate(tr.events)
    want = {"ev_mu": ev.mean(0), "ev_sd": np.maximum(ev.std(0), 1e-6), "ctx_mu": tr.context.mean(0),
            "ctx_sd": np.maximum(tr.context.std(0), 1e-6)}  # floors as in ConnTransformer.set_normaliser
    for name, ref in want.items():
        np.testing.assert_allclose(getattr(m, name).numpy(), ref, rtol=1e-5, atol=1e-6, err_msg=name)


def _tmp_cfg(cfg, tmp_path, **sections):
    """cfg with every written artefact under tmp_path and per-section overrides (model_copy: not re-validated)."""
    paths = cfg.paths.model_copy(update={k: tmp_path / k for k in ("processed", "outputs", "checkpoints", "logs")})
    return cfg.model_copy(update={"paths": paths, **{s: getattr(cfg, s).model_copy(update=u)
                                                     for s, u in sections.items()}})


def _spy(monkeypatch) -> dict[str, list]:
    """Record the arguments of the optimiser, scheduler and gradient-clip calls the training loops make."""
    calls: dict[str, list] = {}
    for owner, name in ((torch.optim, "AdamW"), (torch.optim.lr_scheduler, "OneCycleLR"),
                        (torch.nn.utils, "clip_grad_norm_")):
        real = getattr(owner, name)

        def call(*a, _real=real, _name=name, **k):
            calls.setdefault(_name, []).append((a, k))
            return _real(*a, **k)

        monkeypatch.setattr(owner, name, call)
    return calls


def test_conn_training_smoke(cfg, tmp_path, monkeypatch):
    rng, n = np.random.default_rng(0), 12

    def synthetic(c, splits, purpose):  # stands in for load_windows: no data split is read
        return WindowSet(meta=pl.DataFrame({"window_id": [f"{splits[0]}{i:02d}" for i in range(n)]}),
                         events=_windows(n, rng), context=rng.normal(size=(n, N_C)).astype(np.float32),
                         y=np.arange(n, dtype=np.int64) % len(classes(cfg)))

    monkeypatch.setattr("trilens.models.train.load_windows", synthetic)
    small = _tmp_cfg(cfg, tmp_path, scratch={"d_model": 32, "n_layers": 1, "n_heads": 2, "ffn": 64, "batch_size": 4,
                                             "warmup_frac": 0.2, "grad_clip": 0.5})
    led = Ledger(small.paths.outputs / "ledger.json", small.ledger)
    led.register("windows", [f"train{i:02d}" for i in range(n)])
    led.save()
    calls = _spy(monkeypatch)
    released = train_conn(small, epochs=2)
    with (small.paths.outputs / "training" / "conn_epochs.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["epoch"] for r in rows] == ["1", "2"] and released.exists()
    assert list(rows[0]) == ["epoch", "step", "train_loss", "val_loss", "val_macro_f1", "val_accuracy",
                             "val_unknown_auroc_msp", "lr", "seconds"]
    assert all(math.isfinite(float(r[k])) for r in rows for k in ("train_loss", "val_loss"))
    assert calls["AdamW"][0][1]["weight_decay"] == cfg.scratch.weight_decay
    assert calls["OneCycleLR"][0][1]["pct_start"] == 0.2 and {a[1] for a, _ in calls["clip_grad_norm_"]} == {0.5}


def test_collate_truncates_and_masks(cfg):
    e = [np.ones((cfg.data.max_events + 10, N_F), np.float32), np.ones((2, N_F), np.float32)]
    x, pad, _ = collate(e, np.zeros((2, N_C), np.float32), cfg.data.max_events)
    assert x.shape[1] == cfg.data.max_events and pad[1, 2:].all() and not pad[1, :2].any()


def test_sdpa_matches_math_backend_with_openmp_loaded():
    from sklearn.ensemble import (
        HistGradientBoostingClassifier,  # loads the OpenMP runtime like evaluation does
    )

    HistGradientBoostingClassifier(max_iter=3).fit(np.random.rand(200, 3), np.random.randint(0, 2, 200))
    torch.manual_seed(0)
    q, k, v = (torch.randn(4, 8, 64, 32) for _ in range(3))
    mask = torch.rand(4, 1, 64, 64) > 0.1
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    with sdpa_kernel(SDPBackend.MATH):
        ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    assert not out.isnan().any()
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_stub_shapes():
    assert Tier1MLP()(torch.randn(7, 64)).shape == (7,)
    h = EdgeGNN()(torch.randn(10, 95), torch.randint(0, 4, (10,)), torch.randint(0, 4, (10,)), 4)
    assert h.shape == (4, 256)
    fused, per_view = FusionHead()(torch.randn(2, 3, 256), torch.tensor([[True, False, True], [True, True, True]]))
    assert fused.shape == (2, 6) and per_view.shape == (2, 3, 6)


def test_parameter_limits_scratch(cfg):
    t = parameter_table(cfg, include_pretrained=False)
    assert check_limits(t) == []
    conn = t.filter(t["component"] == "Conn-sequence Transformer")["params"][0]
    assert 1_000_000 < conn < LIMIT_SCRATCH


def test_parameter_limits_flag_violations(cfg):
    big = parameter_table(cfg, include_pretrained=False).with_columns(params=60_000_000)
    assert any("scratch" in p for p in check_limits(big))


@needs_base
def test_parameter_limits_with_pretrained(cfg):
    t = parameter_table(cfg)
    assert check_limits(t) == []
    lora = t.filter(t["kind"] == "pretrained+fine-tuned").row(0, named=True)
    assert lora["params"] < 200_000_000 and lora["trainable"] < 0.02 * lora["params"]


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
def test_lora_adapter_roundtrip_and_padding(cfg, tmp_path):
    from trilens.models.text import build_lora, load_lora, load_tokenizer

    torch.manual_seed(0)
    tok, m = load_tokenizer(cfg.finetune.base_dir), build_lora(cfg.finetune).eval()
    texts = ["[dns] example.com", "[uri] /dvwa/vulnerabilities/sqli/?id=1%27+or+1%3D1"]
    enc = tok(texts, padding=True, return_tensors="pt")
    with torch.inference_mode():
        a = m(**enc).logits
    assert a.shape == (2, 2)
    m.save_pretrained(str(tmp_path))
    m2 = load_lora(cfg.finetune, tmp_path)
    with torch.inference_mode():
        b = m2(**enc).logits
        alone = m2(**tok(texts[:1], return_tensors="pt")).logits
    assert torch.equal(a, b)
    torch.testing.assert_close(alone, b[:1], atol=1e-4, rtol=1e-4)


@needs_base
def test_lora_load_rejects_wrong_adapter(cfg, tmp_path):
    from safetensors.torch import save_file

    from trilens.models.text import load_lora

    save_file({"bogus.weight": torch.zeros(1)}, str(tmp_path / "adapter_model.safetensors"))
    with pytest.raises(RuntimeError, match="adapter keys mismatch"):
        load_lora(cfg.finetune, tmp_path)


@needs_base
def test_lora_training_uses_configured_hyperparameters(cfg, tmp_path, monkeypatch):
    texts = ["[dns] example.com", "[dns] qkdchxxxzn.com", "[ua] Mozilla/5.0", "[ua] sqlmap/1.8#stable"] * 3
    small = _tmp_cfg(cfg, tmp_path, finetune={"batch_size": 4, "epochs": 1, "weight_decay": 0.02, "warmup_frac": 0.2,
                                              "grad_clip": 0.5, "evals_per_epoch": 1})
    small.paths.processed.mkdir()
    pl.DataFrame({"id": [f"s{i:02d}" for i in range(12)], "split": ["train"] * 8 + ["val"] * 4, "text": texts,
                  "label": [0, 1] * 6}).write_parquet(small.paths.processed / "strings.parquet")  # synthetic strings
    led = Ledger(small.paths.outputs / "ledger.json", small.ledger)
    led.register("strings", [f"s{i:02d}" for i in range(8)])
    led.save()
    calls = _spy(monkeypatch)
    released = train_text(small)
    assert calls["AdamW"][0][1]["weight_decay"] == 0.02 and calls["OneCycleLR"][0][1]["pct_start"] == 0.2
    assert [a[1] for a, _ in calls["clip_grad_norm_"]] == [0.5, 0.5]  # two steps of 4 strings
    assert (released / "adapter_model.safetensors").exists()
