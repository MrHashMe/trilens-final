import json
import sys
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
from trilens.pipeline.feedback import FeedbackRecord, FeedbackReservoir
from trilens.pipeline.rules import (
    filter_allowlisted_strings,
    format_rule_hit,
    is_string_allowlisted,
    load_rules,
    match,
    parse_rule_hit,
)
from trilens.pipeline.verdict import (
    SCHEMA_VERSION,
    Evidence,
    PerViewScores,
    Provenance,
    RetrievedEvidence,
    Verdict,
    Views,
    cannot_assess,
)
from trilens.utils.config import Config, config_hash, load_config
from trilens.utils.provenance import ReleaseManifest

PROV = Provenance(config_hash="abc", git_sha="def")


def _raw() -> dict:
    with Path("configs/default.toml").open("rb") as fh:
        return tomllib.load(fh)


def _ev(**over: object) -> Evidence:
    base = {
        "class_probs": {"normal": 0.9, "dos": 0.1},
        "per_view": PerViewScores(
            conn_probs={"normal": 0.9, "dos": 0.1},
            disagreement_traffic=0.0,
            disagreement_score=0.0,
        ),
        "ood_knn_distance": 0.12,
        "ood_energy": -2.4,
        "tier_reached": 2,
        "n_events": 3,
        "n_events_scored": 3,
        "distinct_peers": 1,
        "summary": "Host 192.168.1.2 scored normal.",
    }
    base.update(over)
    return Evidence(**base)  # type: ignore[arg-type]


def test_default_config_validates(cfg):
    assert cfg.ledger.planned_supervised + cfg.ledger.reserved <= cfg.ledger.cap <= 10_000
    assert cfg.ledger.planned_supervised <= 9_500
    assert sum(cfg.data.split_fractions.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(unknown_key=1),  # extra key
        lambda r: r["scratch"].update(d_model="256"),  # strict: no str -> int coercion
        lambda r: r["ledger"].update(windows=9000),  # allocation exceeds the cap
        lambda r: r["data"].update(heldout_families=["ddos"]),  # family in two roles
        lambda r: r["scratch"].update(n_heads=7),  # d_model not divisible by heads
        lambda r: r["evaluation"].update(costs={"missed_attack": 1.0, "typo": 2.0}),
        lambda r: r["pipeline"].update(string_extra_budget=0.02),  # string share must fit inside the budget
    ],
)
def test_bad_config_rejected(mutate):
    raw = _raw()
    mutate(raw)
    with pytest.raises(ValidationError):
        Config.model_validate_json(json.dumps(raw))


def test_config_is_frozen(cfg):
    with pytest.raises(ValidationError):
        cfg.seed = 1  # type: ignore[misc]


def test_conn_record_strict():
    ok = {
        "ts": 1.0,
        "uid": None,
        "orig_h": "192.168.1.2",
        "orig_p": 1,
        "resp_h": "10.0.0.1",
        "resp_p": 80,
        "proto": "tcp",
        "has_dns": False,
        "has_ssl": False,
        "has_http": False,
        "has_weird": False,
    }
    ConnRecord.model_validate(ok)
    for bad in ({**ok, "resp_p": 70000}, {**ok, "orig_p": "80"}, {**ok, "extra": 1}):
        with pytest.raises(ValidationError):
            ConnRecord.model_validate(bad)


def test_verdict_contract_v1():
    assert SCHEMA_VERSION == "trilens.verdict/1.0"
    v = cannot_assess("empty_input", "conn.log is empty", PROV)
    assert v.provenance.schema_version == "trilens.verdict/1.0"
    back = Verdict.model_validate_json(v.model_dump_json())
    assert back == v and back.severity_id == 0 and back.reasons == ["empty_input"]
    with pytest.raises(ValidationError):
        Verdict.model_validate({**v.model_dump(), "reasons": ["made_up_reason"]})
    with pytest.raises(ValidationError):
        Verdict.model_validate({**v.model_dump(), "reasons": []})
    with pytest.raises(ValidationError):
        _ev(string_score=1.5)
    ret = RetrievedEvidence(
        source="attack_v19.2",
        ref_id="T1568.002",
        title="Domain Generation Algorithms",
        tactic="TA0011 Command and Control",
        similarity=0.81,
        snippet="Adversaries may use DGAs.",
    )
    ev = _ev(retrieved=[ret])
    assert ev.retrieved[0].ref_id == "T1568.002"


def test_evidence_class_probs_are_a_distribution():
    _ev(class_probs={"normal": 0.7, "dos": 0.3049})  # off by 0.0049: inside the 0.01 slack
    for bad in ({"normal": 1.2, "dos": -0.2}, {"normal": 0.5, "dos": 0.3}):  # out of [0, 1]; sums to 0.8
        with pytest.raises(ValidationError):
            _ev(class_probs=bad)


def test_verdict_invariants():
    ev = _ev()
    ok = {
        "verdict_id": "v",
        "severity_id": 1,
        "window_id": "w",
        "host": "192.168.1.2",
        "start_time": 0.0,
        "end_time": 300.0,
        "verdict": "normal",
        "reasons": ["normal_above_theta"],
        "views": Views(conn=True, strings=False, image=True),
        "evidence": ev,
        "provenance": PROV,
    }
    ca = cannot_assess("too_few_events", "1 events < 2", PROV).model_dump()
    Verdict.model_validate(ok)
    Verdict.model_validate(ca)
    for bad in (
        {**ok, "evidence": None},  # a scored verdict without its evidence
        {**ok, "end_time": -1.0},  # window ends before it starts
        {**ca, "evidence": ev.model_dump()},  # cannot_assess with evidence
        {**ca, "detail": None},
    ):  # cannot_assess without a detail
        with pytest.raises(ValidationError):
            Verdict.model_validate(bad)


def test_committed_demo_outputs_match_contract():
    d = Path("outputs/demo")
    if not (d / "summary.json").exists():
        pytest.skip("no committed demo output")
    lines = [ln for ln in (d / "verdicts.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    first = json.loads(lines[0])
    if first.get("provenance", {}).get("schema_version") != SCHEMA_VERSION:
        pytest.skip("committed outputs/demo is still intermediate v0.3; regenerate via `just demo-cli`")
    for line in lines:
        Verdict.model_validate_json(line)
    # the committed demo must show the verdict and reason that samples/demo_synthetic/expected.json advertises
    got = {o["window_id"]: (o["verdict"], o["reasons"][0]) for o in map(json.loads, lines)}
    for name, exp in json.loads(
        Path("samples/demo_synthetic/expected.json").read_text(encoding="utf-8")
    ).items():
        verdict, reason = got[exp["window_id"]]
        assert verdict == exp["expected_verdict"], name
        assert reason == exp.get("expected_reason", reason), name
    text = (d / "summary.json").read_text(encoding="utf-8")
    s = DemoSummary.model_validate_json(text)
    assert json.dumps(s.model_dump(), indent=1) + "\n" == text


def test_verdict_id_deterministic():
    a = cannot_assess("too_large", "x", PROV, window_id="w")
    b = cannot_assess("too_large", "x", PROV, window_id="w")
    assert a.verdict_id == b.verdict_id


def test_rules_file_split_tactics_and_a002_string_allowlist():
    rules = load_rules()
    by_id = {r.id: r for r in rules.rules}
    assert {"R001", "R002", "R003", "R004", "A001", "A002"} <= set(by_id)
    assert by_id["R001"].family_hint == "scanning" and by_id["R001"].tactic == "TA0043 Reconnaissance"
    assert by_id["R002"].family_hint == "password" and by_id["R002"].tactic == "TA0006 Credential Access"
    assert by_id["R003"].family_hint == "injection" and by_id["R003"].tactic == "TA0001 Initial Access"
    assert by_id["R004"].family_hint == "injection" and by_id["R004"].tactic == "TA0001 Initial Access"
    assert by_id["R004"].field == "uri" and by_id["R004"].action == "malicious"
    assert by_id["A002"].action == "ignore_string" and by_id["A002"].match_mode == "suffix"

    # Match accuracy + 3-part format/parse roundtrip
    h_scan = match(rules, ["[ua] Mozilla/5.0 (compatible; Nmap Scripting Engine)"], "192.168.1.5")
    h_pass = match(rules, ["[ua] Hydra v9.1"], "192.168.1.5")
    h_inj = match(rules, ["[ua] sqlmap/1.4.7"], "192.168.1.5")
    h_nul_raw = match(rules, ["[uri] portal.local/download?f=../../etc/passwd\x00.png"], "192.168.1.5")
    h_nul_pct = match(rules, ["[uri] /api/item?id=1%00.json"], "192.168.1.5")
    h_nul_esc = match(rules, [r"[uri] /api/item\x00"], "192.168.1.5")
    assert [r.id for r in h_scan] == ["R001"] and parse_rule_hit(format_rule_hit(h_scan[0])) == (
        "R001",
        "malicious",
        "scanning",
    )
    assert [r.id for r in h_pass] == ["R002"] and parse_rule_hit(format_rule_hit(h_pass[0])) == (
        "R002",
        "malicious",
        "password",
    )
    assert [r.id for r in h_inj] == ["R003"] and parse_rule_hit(format_rule_hit(h_inj[0])) == (
        "R003",
        "malicious",
        "injection",
    )
    assert [r.id for r in h_nul_raw] == ["R004"] and parse_rule_hit(format_rule_hit(h_nul_raw[0])) == (
        "R004",
        "malicious",
        "injection",
    )
    assert [r.id for r in h_nul_pct] == ["R004"] and [r.id for r in h_nul_esc] == ["R004"]
    assert match(rules, ["[uri] /api/v1/patients?page=100&offset=00&q=100%20ok"], "192.168.1.5") == []
    assert parse_rule_hit("R001:malicious") == ("R001", "malicious", None)  # legacy 2-part compat

    # A002 ignores mDNS/.arpa strings ONLY; never window-level override; never allowlists CDNs or spoofed suffixes
    assert match(rules, ["[dns] _ipp._tcp.local"], "192.168.1.5") == []
    assert is_string_allowlisted(rules, "[dns] _ipp._tcp.local")
    assert is_string_allowlisted(rules, "[dns] 1.1.168.192.in-addr.arpa")
    assert is_string_allowlisted(rules, "[dns] 1.0.0.0.ip6.arpa")
    assert not is_string_allowlisted(rules, "[dns] evil.local.attacker.com")
    assert not is_string_allowlisted(rules, "[dns] d123abc.cloudfront.net")
    kept, trig = filter_allowlisted_strings(rules, ["[dns] _ipp._tcp.local", "[dns] d123abc.cloudfront.net"])
    assert kept == ["[dns] d123abc.cloudfront.net"] and trig == ["A002"]


def test_feedback_contract_and_reservoir_cap():
    with pytest.raises(ValidationError):
        FeedbackRecord(
            verdict_id="11111111-2222-4333-8444-555555555555",
            analyst_action="relabel",
            corrected_label=None,
            timestamp_utc="2026-11-23T00:00:00+00:00",
        )
    res = FeedbackReservoir(capacity=400, seed=7)
    for i in range(600):
        res.add(
            FeedbackRecord(
                verdict_id=f"00000000-0000-4000-8000-{i:012d}",
                analyst_action="confirm",
                corrected_label="scanning",
                timestamp_utc="2026-11-23T00:00:00+00:00",
            )
        )
    assert res.seen == 600 and len(res.items) == 400 and len(res.ledger_ids()) == 400
    with pytest.raises(ValueError):
        FeedbackReservoir(capacity=401)


def test_prose_word_counter_preserves_italic_prose_and_strips_tables_and_captions():
    sys.path.insert(0, str(Path("tools/report").resolve()))
    import check_prose_pages

    md = (
        "<!-- comment should vanish -->\n"
        "*Primary:* This italicized sentence MUST be counted.\n\n"
        "| Col A | Col B |\n|---|---|\n| 1 | 2 |\n\n"
        "![Architecture](outputs/figures/arch.png)\n"
        "*Figure 1: Architecture diagram caption should NOT be counted.*\n"
        "*Table 2: Summary caption should NOT be counted.*\n"
        "*Tab. 3: Abbreviated table caption excluded.*\n"
        "*Fig. 4: Abbreviated figure caption excluded.*\n\n"
        "```mermaid\nflowchart LR\n  A --> B\n```\n"
        "Final concluding prose words.\n"
    )
    prose = check_prose_pages.extract_prose(md)
    assert "italicized sentence MUST be counted" in prose
    assert "Final concluding prose words" in prose
    assert "Architecture diagram caption" not in prose
    assert "Summary caption" not in prose
    assert "flowchart LR" not in prose
    assert "Col A" not in prose
    assert check_prose_pages.count_prose_words(md) == 11


def test_load_config_path(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text(
        Path("configs/default.toml").read_text(encoding="utf-8") + "\n[extra]\nx = 1\n", encoding="utf-8"
    )
    with pytest.raises(ValidationError):
        load_config(p)


def _system(**over: object) -> dict:
    iv = {"value": 0.5, "ci_low": 0.4, "ci_high": 0.6}
    base = {n: iv for n in SystemResult.model_fields if n not in ("system", "verdicts", "ood_auroc_heldout")}
    return {"system": "x", **base, "verdicts": {"normal": 1, "malicious": 2, "anomalous": 3}, **over}


def test_evaluation_result_contract():
    SystemResult.model_validate(_system())
    with pytest.raises(ValidationError):
        Interval(value=0.5, ci_low=0.6, ci_high=0.4)  # bounds reversed
    for bad in (
        _system(unknown_to_normal_leakage={"value": 1.2, "ci_low": 1.1, "ci_high": 1.3}),  # rate > 1
        _system(verdicts={"benign": 1}),  # unknown verdict
        _system(cost_per_1000={"value": -1.0, "ci_low": -2.0, "ci_high": 0.0}),
    ):  # negative cost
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
    ok = {
        "meta": pl.DataFrame({"window_id": ["a", "b"]}),
        "events": [np.zeros((3, n_f), np.float32)] * 2,
        "context": np.zeros((2, n_c), np.float32),
        "y": np.zeros(2, np.int64),
    }
    assert len(WindowSet(**ok)) == 2
    for bad in (
        {**ok, "y": np.zeros(3, np.int64)},  # labels for a window that does not exist
        {**ok, "events": [np.zeros((0, n_f), np.float32)] * 2},  # a window without events
        {**ok, "events": [np.zeros((3, n_f + 1), np.float32)] * 2},  # wrong feature width
        {**ok, "context": np.zeros((2, n_c + 1), np.float32)},
    ):
        with pytest.raises(ValidationError):
            WindowSet(**bad)


def test_release_manifest_contract():
    f = {"file": "conn/x.safetensors", "sha256": "0" * 64}
    entry = {
        "selected_from": "x",
        "files": [f],
        "validation": {"val_macro_f1": 0.9},
        "git_sha": "a",
        "config_hash": "b",
    }
    ReleaseManifest.model_validate({"conn": entry})
    with pytest.raises(ValidationError):
        ReleaseManifest.model_validate({"conn": {**entry, "files": [{**f, "sha256": "not-a-hash"}]}})
    p = Path("checkpoints/release/manifest.json")
    if p.exists():
        m = ReleaseManifest.model_validate_json(p.read_text(encoding="utf-8"))
        assert m.conn is not None and m.text is not None
        for f in m.conn.files + m.text.files:  # a checkout must reproduce the released bytes exactly
            assert sha256_file(p.parent / f.file) == f.sha256, f.file


@pytest.mark.filterwarnings(
    "ignore:Pydantic serializer warnings"
)  # a Windows path injected into a Path field
def test_config_hash_is_platform_independent(cfg):
    win = cfg.paths.model_copy(update={"processed": PureWindowsPath(*cfg.paths.processed.parts)})
    assert config_hash(cfg.model_copy(update={"paths": win})) == config_hash(cfg)


def test_r4_m1_strict_semantic_validators(tmp_path):
    """R4-M1 & R3-H2: Verdict/Evidence/Rule/RuleSet/FeedbackRecord reject hostile semantic contradictions."""
    from trilens.pipeline.feedback import load_feedback
    from trilens.pipeline.rules import Rule, RuleSet

    ev = _ev()
    ok = {
        "verdict_id": "v",
        "severity_id": 1,
        "window_id": "w",
        "host": "192.168.1.2",
        "start_time": 0.0,
        "end_time": 300.0,
        "verdict": "normal",
        "reasons": ["normal_above_theta"],
        "confidence": 0.9,
        "views": Views(conn=True, strings=False, image=True),
        "evidence": ev,
        "provenance": PROV,
    }
    ca = cannot_assess("missing_conn_log", "no conn.log", PROV).model_dump()
    for bad in (
        {**ok, "reasons": ["missing_conn_log"]},
        {**ok, "severity_id": 4},
        {**ok, "family": "dos"},
        {**ca, "confidence": 0.95},
        {**ca, "family": "dos"},
        {**ca, "reasons": ["normal_above_theta"]},
    ):
        with pytest.raises(ValidationError):
            Verdict.model_validate(bad)

    with pytest.raises(ValidationError):
        _ev(n_events=5, n_events_scored=500)
    with pytest.raises(ValidationError):
        _ev(top_strings=["x" * 600])

    with pytest.raises(ValidationError):
        Rule(id="R999", action="malicious", field="host", contains=[], rationale="empty malicious host rule")
    r1 = Rule(id="R001", action="malicious", field="ua", contains=["nmap"], rationale="scan")
    with pytest.raises(ValidationError):
        RuleSet(rules=[r1, r1])

    with pytest.raises(ValidationError):
        FeedbackRecord(
            verdict_id="12345678-1234-4234-8234-1234567890ab",
            analyst_action="confirm",
            timestamp_utc="not-a-timestamp",
        )
    fb_file = tmp_path / "feedback.jsonl"
    valid_fb = FeedbackRecord(
        verdict_id="12345678-1234-4234-8234-1234567890ab",
        analyst_action="confirm",
        timestamp_utc="2026-11-23T00:00:00+00:00",
    )
    fb_file.write_text(valid_fb.model_dump_json() + "\n{CORRUPT_LINE\n", encoding="utf-8")
    loaded = load_feedback(fb_file)
    assert len(loaded) == 1 and loaded[0].verdict_id == valid_fb.verdict_id


def test_separated_confidence_semantics_contract():
    """AI 1 #5 (Guo et al. 2017): Verdict separates class_probability, review_priority, and rule_evidence."""
    ev = _ev()
    base = {
        "verdict_id": "v-sep",
        "window_id": "192.168.1.2|1",
        "host": "192.168.1.2",
        "start_time": 0.0,
        "end_time": 300.0,
        "views": Views(conn=True, strings=False, image=True),
        "evidence": ev,
        "provenance": PROV,
    }
    # Valid separated semantics across all 4 verdict regimes
    v_norm = Verdict.model_validate(
        {
            **base,
            "severity_id": 1,
            "verdict": "normal",
            "reasons": ["normal_above_theta"],
            "confidence": 0.98,
            "class_probability": 0.98,
        }
    )
    assert (
        v_norm.class_probability == 0.98 and v_norm.review_priority is None and v_norm.rule_evidence is None
    )

    v_mal_neural = Verdict.model_validate(
        {
            **base,
            "severity_id": 4,
            "verdict": "malicious",
            "reasons": ["attack_above_tau_m"],
            "family": "dos",
            "tactic": "TA0040 Impact",
            "confidence": 0.96,
            "class_probability": 0.96,
        }
    )
    assert v_mal_neural.class_probability == 0.96 and v_mal_neural.rule_evidence is None

    v_mal_rule = Verdict.model_validate(
        {
            **base,
            "severity_id": 4,
            "verdict": "malicious",
            "reasons": ["tier0_rule"],
            "family": "scanning",
            "tactic": "TA0043 Reconnaissance",
            "confidence": 1.0,
            "rule_evidence": "R001 (scanning; TA0043 Reconnaissance) — deterministic signature match",
        }
    )
    assert (
        v_mal_rule.class_probability is None
        and v_mal_rule.review_priority is None
        and v_mal_rule.rule_evidence
    )

    v_anom = Verdict.model_validate(
        {
            **base,
            "severity_id": 3,
            "verdict": "anomalous",
            "reasons": ["views_disagree"],
            "confidence": 0.82,
            "review_priority": 0.82,
        }
    )
    assert (
        v_anom.class_probability is None and v_anom.review_priority == 0.82 and v_anom.rule_evidence is None
    )

    ca = cannot_assess("no_local_hosts", "0% local host coverage", PROV).model_dump()
    assert ca["class_probability"] is None and ca["review_priority"] is None and ca["rule_evidence"] is None

    # Contradictory semantic blurs MUST be rejected by StrictModel
    for bad in (
        {**ca, "class_probability": 0.9},
        {**ca, "review_priority": 0.5},
        {**ca, "rule_evidence": "R001"},
        {
            **base,
            "severity_id": 1,
            "verdict": "normal",
            "reasons": ["normal_above_theta"],
            "review_priority": 0.3,
        },
        {
            **base,
            "severity_id": 1,
            "verdict": "normal",
            "reasons": ["normal_above_theta"],
            "rule_evidence": "R001",
        },
        {**base, "severity_id": 3, "verdict": "anomalous", "reasons": ["ood_knn"], "class_probability": 0.9},
        {
            **base,
            "severity_id": 4,
            "verdict": "malicious",
            "reasons": ["tier0_rule"],
            "class_probability": 1.0,
        },
        {
            **base,
            "severity_id": 4,
            "verdict": "malicious",
            "reasons": ["attack_above_tau_m"],
            "rule_evidence": "R001",
        },
    ):
        with pytest.raises(ValidationError):
            Verdict.model_validate(bad)


def test_dissent_note_flags_views_above_half_on_normal_verdicts_only():
    """A view above 0.5 malicious is named on a normal verdict; no note otherwise (display only)."""
    from trilens.pipeline.demo import _dissent_note

    quiet = PerViewScores(
        conn_probs={"normal": 0.98, "dos": 0.02}, disagreement_traffic=0.0, disagreement_score=0.0
    )
    loud = quiet.model_copy(update={"text_malicious_prob": 0.889})
    assert _dissent_note("normal", quiet, "normal") is None
    assert _dissent_note("anomalous", loud, "normal") is None
    note = _dissent_note("normal", loud, "normal")
    assert note is not None and "strings view 0.89" in note and "connection" not in note


def test_internal_error_is_a_cannot_assess_reason():
    """Unexpected pipeline failures are reported as internal_error, not blamed on the input."""
    ca = cannot_assess("internal_error", "KeyError: 'x'", PROV)
    assert ca.verdict == "cannot_assess" and ca.reasons == ["internal_error"]
