"""Demo parity: raw Zeek logs through the demo give the verdicts the evaluation path gives for the same windows."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from conftest import needs_data, needs_release, rows

from trilens.data.dataset import load_windows
from trilens.data.zeek import write_zeek
from trilens.evaluation.calibration import softmax
from trilens.pipeline.demo import DemoSummary, assess, run_demo
from trilens.pipeline.triage import Scorer, Thresholds, decide, load_thresholds, text_sha256
from trilens.pipeline.verdict import Provenance


@needs_data
@needs_release
def test_demo_matches_evaluation_path(cfg):
    sets = [cfg.paths.samples / "zeek" / n for n in ("val_mix", "val_abstain")]
    if not all((p / "conn.log").exists() for p in sets):
        pytest.skip("demo samples not built (run `just demo` once)")
    th, scorer = load_thresholds(cfg.pipeline.thresholds_file), Scorer(cfg)
    va = load_windows(cfg, ("val",), purpose="test")
    probs = softmax(scorer.conn_logits(va), th.temperature)
    s = scorer.string_scores([list(x or []) for x in va.meta["strings"].to_list()])
    verdict, reason, _ = decide(probs, s, scorer.rule_hits(va), th.theta, th.tau_m, th.tau_s)
    row = {w: i for i, w in enumerate(va.meta["window_id"].to_list())}
    for path in sets:
        got = assess(path, cfg, scorer, th, scorer.provenance(None))
        truth = json.loads((path.parent / f"{path.name}.labels.json").read_text(encoding="utf-8"))
        assert sorted(v.window_id for v in got) == sorted(r["window_id"] for r in truth)  # every window, no extras
        for v in got:
            i = row[v.window_id]
            assert (v.verdict, v.reasons[0]) == (verdict[i], reason[i]), v.window_id
            assert np.allclose(list(v.evidence.class_probs.values()), probs[i], atol=6e-5), v.window_id
            assert v.evidence.n_events_scored == len(va.events[i])


def test_failure_past_parsing_is_structured_per_input(tmp_path, cfg, monkeypatch):
    class Broken:  # a scorer that fails on valid, windowed input
        def __init__(self, cfg):
            pass

        def provenance(self, _):
            return Provenance(config_hash="abc", git_sha="def")

        def conn_logits(self, ws):
            raise RuntimeError("scorer failed")

    th = Thresholds(temperature=1.0, theta=0.5, tau_m=0.9, tau_s=0.9, budget=0.02, string_extra_budget=0.01,
                    validation={}, provenance={})
    monkeypatch.setattr("trilens.pipeline.demo.Scorer", Broken)
    monkeypatch.setattr("trilens.pipeline.demo.load_thresholds", lambda _: th)
    good = tmp_path / "zeek"
    write_zeek(rows(5).with_columns(label=pl.lit(None, pl.Int8), family=pl.lit(None, pl.String)), good)
    out = cfg.model_copy(update={"paths": cfg.paths.model_copy(update={"outputs": tmp_path / "out"})})
    s = run_demo(out, [good, Path("samples/malformed/empty_file")])
    got = [(w.verdict, w.reasons, w.detail) for i in s.inputs for w in i.windows]
    assert got[0] == ("cannot_assess", ["malformed_input"], "RuntimeError: scorer failed")
    assert got[1][:2] == ("cannot_assess", ["empty_input"])  # the next input is still assessed
    DemoSummary.model_validate_json((tmp_path / "out" / "demo" / "summary.json").read_text(encoding="utf-8"))
    assert not any(b"\r" in p.read_bytes() for p in (tmp_path / "out" / "demo").iterdir())  # LF on every platform


def test_verdict_provenance_hashes_a_crlf_thresholds_copy_as_committed(tmp_path, cfg):
    crlf = tmp_path / "thresholds.json"
    crlf.write_bytes(cfg.pipeline.thresholds_file.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    s = Scorer.__new__(Scorer)  # provenance needs no model
    s.cfg, s.conn_sha, s.text_sha = cfg, None, None
    assert s.provenance(crlf).thresholds_sha256 == text_sha256(cfg.pipeline.thresholds_file)


def test_thresholds_hash_ignores_checkout_line_endings(tmp_path):
    lf, crlf = tmp_path / "lf.json", tmp_path / "crlf.json"
    lf.write_bytes(b'{\n "theta": 0.5\n}\n')
    crlf.write_bytes(b'{\r\n "theta": 0.5\r\n}\r\n')
    assert text_sha256(lf) == text_sha256(crlf) == hashlib.sha256(lf.read_bytes()).hexdigest()


def test_committed_demo_provenance_names_the_committed_thresholds(cfg):
    # The committed demo names the committed thresholds file: its LF hash, not that of a Windows-written CRLF copy
    want = hashlib.sha256(cfg.pipeline.thresholds_file.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    demo = cfg.paths.outputs / "demo"
    got = {json.loads(line)["provenance"]["thresholds_sha256"]
           for line in (demo / "verdicts.jsonl").read_text(encoding="utf-8").splitlines()}
    got.add(json.loads((demo / "summary.json").read_text(encoding="utf-8"))["provenance"]["thresholds_sha256"])
    assert got == {want}
