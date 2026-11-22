import json
import tomllib
from pathlib import Path, PureWindowsPath

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError

from trilens.data.dataset import WindowSet
from trilens.data.fetch import sha256_file
from trilens.data.schema import ConnRecord
from trilens.data.windows import CONTEXT, event_feature_names
from trilens.evaluation.results import EvaluationResult, Interval, SystemResult
from trilens.pipeline.demo import DemoSummary
from trilens.pipeline.rules import load_rules
from trilens.pipeline.verdict import Evidence, Provenance, Verdict, cannot_assess
from trilens.utils.config import Config, config_hash, load_config
from trilens.utils.provenance import ReleaseManifest

PROV = Provenance(config_hash="abc", git_sha="def")


def _raw() -> dict:
    with Path("configs/default.toml").open("rb") as fh:
        return tomllib.load(fh)


def test_default_config_validates(cfg):
    assert cfg.ledger.windows + cfg.ledger.strings + cfg.ledger.reserved <= cfg.ledger.cap <= 10_000
    assert sum(cfg.data.split_fractions.values()) == pytest.approx(1.0)


@pytest.mark.parametrize("mutate", [
    lambda r: r.update(unknown_key=1),                                   # extra key
    lambda r: r["scratch"].update(d_model="256"),                        # strict: no str -> int coercion
    lambda r: r["ledger"].update(windows=9000),                          # allocation exceeds the cap
    lambda r: r["data"].update(heldout_families=["ddos"]),               # family in two roles
    lambda r: r["scratch"].update(n_heads=7),                            # d_model not divisible by heads
    lambda r: r["evaluation"].update(costs={"missed_attack": 1.0, "typo": 2.0}),
    lambda r: r["pipeline"].update(string_extra_budget=0.02),             # string share must fit inside the budget
])
def test_bad_config_rejected(mutate):
    raw = _raw()
    mutate(raw)
    with pytest.raises(ValidationError):
        Config.model_validate_json(json.dumps(raw))


def test_config_is_frozen(cfg):
    with pytest.raises(ValidationError):
        cfg.seed = 1  # type: ignore[misc]


def test_conn_record_strict():
    ok = {"ts": 1.0, "uid": None, "orig_h": "192.168.1.2", "orig_p": 1, "resp_h": "10.0.0.1", "resp_p": 80,
          "proto": "tcp", "has_dns": False, "has_ssl": False, "has_http": False, "has_weird": False}
    ConnRecord.model_validate(ok)
    for bad in ({**ok, "resp_p": 70000}, {**ok, "orig_p": "80"}, {**ok, "extra": 1}):
        with pytest.raises(ValidationError):
            ConnRecord.model_validate(bad)


def test_verdict_contract():
    v = cannot_assess("empty_input", "conn.log is empty", PROV)
    back = Verdict.model_validate_json(v.model_dump_json())
    assert back == v and back.severity_id == 0 and back.reasons == ["empty_input"]
    with pytest.raises(ValidationError):
        Verdict.model_validate({**v.model_dump(), "reasons": ["made_up_reason"]})
    with pytest.raises(ValidationError):
        Verdict.model_validate({**v.model_dump(), "reasons": []})
    with pytest.raises(ValidationError):
        Evidence(class_probs={"normal": 1.0}, string_score=1.5, n_events=1, n_events_scored=1, distinct_peers=1)


def test_evidence_class_probs_are_a_distribution():
    kw = {"n_events": 3, "n_events_scored": 3, "distinct_peers": 1}
    Evidence(class_probs={"normal": 0.7, "dos": 0.3049}, **kw)  # off by 0.0049: inside the 0.01 slack
    for bad in ({"normal": 1.2, "dos": -0.2}, {"normal": 0.5, "dos": 0.3}):  # out of [0, 1]; sums to 0.8
        with pytest.raises(ValidationError):
            Evidence(class_probs=bad, **kw)


def test_verdict_invariants():
    ev = Evidence(class_probs={"normal": 0.9, "dos": 0.1}, n_events=3, n_events_scored=3, distinct_peers=1)
    ok = {"verdict_id": "v", "severity_id": 1, "window_id": "w", "host": "192.168.1.2", "start_time": 0.0,
          "end_time": 300.0, "verdict": "normal", "reasons": ["normal_above_theta"], "evidence": ev, "provenance": PROV}
    ca = cannot_assess("too_few_events", "1 events < 2", PROV).model_dump()
    Verdict.model_validate(ok)
    Verdict.model_validate(ca)
    for bad in ({**ok, "evidence": None},             # a scored verdict without its evidence
                {**ok, "end_time": -1.0},             # window ends before it starts
                {**ca, "evidence": ev.model_dump()},  # cannot_assess with evidence
                {**ca, "detail": None}):              # cannot_assess without a detail
        with pytest.raises(ValidationError):
            Verdict.model_validate(bad)


def test_committed_demo_outputs_match_contract():
    d = Path("outputs/demo")
    if not (d / "summary.json").exists():
        pytest.skip("no committed demo output")
    for line in (d / "verdicts.jsonl").read_text(encoding="utf-8").splitlines():
        Verdict.model_validate_json(line)
    text = (d / "summary.json").read_text(encoding="utf-8")
    s = DemoSummary.model_validate_json(text)
    assert json.dumps(s.model_dump(), indent=1) + "\n" == text  # same JSON shape and key order as run_demo writes


def test_verdict_id_deterministic():
    a = cannot_assess("too_large", "x", PROV, window_id="w")
    b = cannot_assess("too_large", "x", PROV, window_id="w")
    assert a.verdict_id == b.verdict_id


def test_rules_file_validates():
    rules = load_rules()
    assert {r.id for r in rules.rules} >= {"R001", "A001"}


def test_load_config_path(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text(Path("configs/default.toml").read_text(encoding="utf-8") + "\n[extra]\nx = 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(p)


def _system(**over: object) -> dict:
    iv = {"value": 0.5, "ci_low": 0.4, "ci_high": 0.6}
    base = {n: iv for n in SystemResult.model_fields if n not in ("system", "verdicts", "ood_auroc_heldout")}
    return {"system": "x", **base, "verdicts": {"normal": 1, "malicious": 2, "anomalous": 3}, **over}


def test_evaluation_result_contract():
    SystemResult.model_validate(_system())
    with pytest.raises(ValidationError):
        Interval(value=0.5, ci_low=0.6, ci_high=0.4)                                         # bounds reversed
    for bad in (_system(unknown_to_normal_leakage={"value": 1.2, "ci_low": 1.1, "ci_high": 1.3}),  # rate > 1
                _system(verdicts={"benign": 1}),                                             # unknown verdict
                _system(cost_per_1000={"value": -1.0, "ci_low": -2.0, "ci_high": 0.0})):     # negative cost
        with pytest.raises(ValidationError):
            SystemResult.model_validate(bad)


def test_committed_metrics_match_contract():
    p = Path("outputs/eval/metrics.json")
    if not p.exists():
        pytest.skip("no committed evaluation output")
    r = EvaluationResult.model_validate_json(p.read_text(encoding="utf-8"))
    assert r.split == "report_test" and any(s.system.startswith("TriLens") for s in r.systems)


def test_window_set_shapes():
    n_f, n_c = len(event_feature_names()), len(CONTEXT)
    ok = {"meta": pl.DataFrame({"window_id": ["a", "b"]}), "events": [np.zeros((3, n_f), np.float32)] * 2,
          "context": np.zeros((2, n_c), np.float32), "y": np.zeros(2, np.int64)}
    assert len(WindowSet(**ok)) == 2
    for bad in ({**ok, "y": np.zeros(3, np.int64)},                       # labels for a window that does not exist
                {**ok, "events": [np.zeros((0, n_f), np.float32)] * 2},   # a window without events
                {**ok, "events": [np.zeros((3, n_f + 1), np.float32)] * 2},  # wrong feature width
                {**ok, "context": np.zeros((2, n_c + 1), np.float32)}):
        with pytest.raises(ValidationError):
            WindowSet(**bad)


def test_release_manifest_contract():
    f = {"file": "conn/x.safetensors", "sha256": "0" * 64}
    entry = {"selected_from": "x", "files": [f], "validation": {"val_macro_f1": 0.9}, "git_sha": "a", "config_hash": "b"}
    ReleaseManifest.model_validate({"conn": entry})
    with pytest.raises(ValidationError):
        ReleaseManifest.model_validate({"conn": {**entry, "files": [{**f, "sha256": "not-a-hash"}]}})
    p = Path("checkpoints/release/manifest.json")
    if p.exists():
        m = ReleaseManifest.model_validate_json(p.read_text(encoding="utf-8"))
        assert m.conn is not None and m.text is not None
        for f in m.conn.files + m.text.files:  # a checkout must reproduce the released bytes exactly
            assert sha256_file(p.parent / f.file) == f.sha256, f.file


@pytest.mark.filterwarnings("ignore:Pydantic serializer warnings")  # a Windows path injected into a Path field
def test_config_hash_is_platform_independent(cfg):
    win = cfg.paths.model_copy(update={"processed": PureWindowsPath(*cfg.paths.processed.parts)})
    assert config_hash(cfg.model_copy(update={"paths": win})) == config_hash(cfg)
