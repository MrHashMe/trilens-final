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
    with pytest.raises(SystemExit, match="run `just install` first"):
        main(["--config", str(cfg), "demo"])
    logger.remove()
    errors = [x for x in (tmp_path / "logs" / "demo.log").read_text(encoding="utf-8").splitlines() if "| ERROR" in x]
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


@pytest.mark.parametrize(("section", "key", "value"), [
    ("scratch", "warmup_frac", 0.0), ("scratch", "warmup_frac", 1.0), ("scratch", "grad_clip", 0.0),
    ("finetune", "weight_decay", -0.1), ("finetune", "warmup_frac", 1.5), ("finetune", "grad_clip", -1.0),
    ("finetune", "evals_per_epoch", 0), ("finetune", "evals_per_epoch", 1.5),
])
def test_bad_training_hyperparameters_rejected(section, key, value):
    with DEFAULT.open("rb") as fh:
        raw = tomllib.load(fh)
    raw[section][key] = value
    with pytest.raises(ValidationError, match=f"{section}.{key}"):
        Config.model_validate_json(json.dumps(raw))
