"""CLI failure handling (logged, clean exit codes), the log file sink and the training hyper-parameters in config."""

import json
import sys
import tomllib
from pathlib import Path

import pytest
from loguru import logger
from pydantic import ValidationError

from trilens.cli import main
from trilens.utils.config import Config
from trilens.utils.logs import setup_logging

DEFAULT = Path("configs/default.toml")


@pytest.fixture(autouse=True)
def _restore_sinks():
    yield
    logger.remove()  # closes the tmp log files (Windows cannot delete open files)
    logger.add(sys.stderr)


def _config(tmp_path: Path, *subs: tuple[str, str]) -> Path:
    """default.toml with logs, outputs and samples under tmp_path and each (old, new) substitution applied once."""
    text = DEFAULT.read_text(encoding="utf-8")
    tmp = [(f'{k} = "{k}"', f'{k} = "{(tmp_path / k).as_posix()}"') for k in ("logs", "outputs", "samples")]
    for old, new in [*tmp, *subs]:
        assert text.count(old) == 1, old
        text = text.replace(old, new)
    (path := tmp_path / "c.toml").write_text(text, encoding="utf-8")
    return path


def test_log_file_sink(tmp_path):
    setup_logging(tmp_path, "t")
    logger.info("sink check")
    logger.remove()
    assert "sink check" in (tmp_path / "t.log").read_text(encoding="utf-8")


def test_demo_without_base_weights_exits_with_hint_and_logs_error(tmp_path):
    cfg = _config(
        tmp_path,
        (
            'production_backbone = "minilm"\nmodel_dir = "models/all-minilm-l6-v2"',
            f'production_backbone = "minilm"\nmodel_dir = "{(tmp_path / "none").as_posix()}"',
        ),
    )
    with pytest.raises(SystemExit, match="run `just install-runtime` first"):
        main(["--config", str(cfg), "demo"])
    logger.remove()
    errors = [
        x for x in (tmp_path / "logs" / "demo.log").read_text(encoding="utf-8").splitlines() if "| ERROR" in x
    ]
    assert len(errors) == 1 and "command stopped" in errors[0] and "just install" in errors[0]


def test_invalid_config_one_error_line_exit_2(tmp_path):
    lines: list[str] = []
    logger.add(lines.append, level="ERROR", format="{message}")
    with pytest.raises(SystemExit) as e:
        main(["--config", str(_config(tmp_path, ("lr = 3e-4", "lr = 3.0"))), "params"])
    assert e.value.code == 2 and len(lines) == 1 and "scratch.lr: Input should be less than 1" in lines[0]


def test_training_hyperparameters_keep_the_former_literals(cfg):
    assert (cfg.scratch.warmup_frac, cfg.scratch.grad_clip) == (0.1, 1.0)
    ft = cfg.finetune
    assert (ft.weight_decay, ft.warmup_frac, ft.grad_clip, ft.evals_per_epoch) == (0.01, 0.1, 1.0, 3)


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("scratch", "warmup_frac", 0.0),
        ("scratch", "warmup_frac", 1.0),
        ("scratch", "grad_clip", 0.0),
        ("finetune", "weight_decay", -0.1),
        ("finetune", "warmup_frac", 1.5),
        ("finetune", "grad_clip", -1.0),
        ("finetune", "evals_per_epoch", 0),
        ("finetune", "evals_per_epoch", 1.5),
    ],
)
def test_bad_training_hyperparameters_rejected(section, key, value):
    with DEFAULT.open("rb") as fh:
        raw = tomllib.load(fh)
    raw[section][key] = value
    with pytest.raises(ValidationError, match=f"{section}.{key}"):
        Config.model_validate_json(json.dumps(raw))


def test_print_summary_separates_signals_and_exposes_v14_fields(capsys, tmp_path):
    from types import SimpleNamespace

    from trilens.cli import _print_summary
    from trilens.pipeline.demo import InputSummary, WindowSummary

    summary = SimpleNamespace(
        inputs=[
            InputSummary(
                input="samples/demo_synthetic/all",
                verdicts=5,
                by_verdict={"normal": 1, "malicious": 2, "anomalous": 1, "cannot_assess": 1},
                windows=[
                    WindowSummary(
                        window_id="192.168.10.21|5800000",
                        verdict="normal",
                        reasons=["normal_above_theta"],
                        family=None,
                        confidence=0.9969,
                        class_probability=0.9969,
                        dissent_note="Verdict is normal, but malicious probability was strings view 0.68.",
                        true_group="normal",
                        detail=None,
                    ),
                    WindowSummary(
                        window_id="192.168.10.88|5800000",
                        verdict="malicious",
                        reasons=["tier0_rule"],
                        family="scanning",
                        confidence=1.0,
                        rule_evidence="R001 (scanning; TA0043 Reconnaissance) — deterministic signature match",
                        true_group="attack:scanning",
                        detail=None,
                    ),
                    WindowSummary(
                        window_id="192.168.10.99|5800000",
                        verdict="malicious",
                        reasons=["attack_above_tau_m"],
                        family="dos",
                        confidence=0.9812,
                        class_probability=0.9812,
                        true_group=None,
                        detail=None,
                    ),
                    WindowSummary(
                        window_id="192.168.10.42|5800000",
                        verdict="anomalous",
                        reasons=["views_disagree"],
                        family=None,
                        confidence=0.7887,
                        review_priority=0.7887,
                        likely_family="password",
                        likely_family_prob=0.6123,
                        events_subsampled=True,
                        true_group=None,
                        detail=None,
                    ),
                    WindowSummary(
                        window_id=None,
                        verdict="cannot_assess",
                        reasons=["empty_input"],
                        family=None,
                        confidence=None,
                        true_group=None,
                        detail="empty_file: empty",
                    ),
                ],
            )
        ]
    )
    _print_summary(summary, tmp_path / "verdicts.jsonl")
    out = capsys.readouterr().out
    assert "conf=" not in out
    assert "p=0.9969" in out
    assert "rule=R001" in out
    assert "p=0.9812" in out
    assert "prio=0.7887" in out
    assert "likely_family=password(0.61)" in out
    assert "[subsampled]" in out
    assert "[dissent: Verdict is normal, but malicious probability was strings view 0.68.]" in out
    assert "score=-" in out


def test_cli_predict_disable_text_flag_threads_to_run_predict(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from trilens import cli as cli_mod
    from trilens.pipeline import demo as demo_mod

    seen: list[bool] = []

    def _fake_predict(target, cfg, *, local_nets=None, out_dir=None, disable_text=False):
        seen.append(disable_text)
        return SimpleNamespace(inputs=[])

    monkeypatch.setattr(cli_mod, "_need", lambda *a, **k: None)
    monkeypatch.setattr(cli_mod, "_need_text_backbone", lambda *a, **k: None)
    monkeypatch.setattr(demo_mod, "run_predict", _fake_predict)

    cfg_path = _config(tmp_path)
    main(["--config", str(cfg_path), "predict", str(tmp_path), "--out", str(tmp_path / "p1")])
    main(
        ["--config", str(cfg_path), "predict", str(tmp_path), "--out", str(tmp_path / "p2"), "--disable-text"]
    )
    assert seen == [False, True]
