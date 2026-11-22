"""`trilens` command line: one subcommand per Justfile recipe step. Runtime is offline; only `fetch` uses the network."""

import os

# Local weights only: no Hugging Face Hub calls or telemetry at run time (`fetch` uses plain pinned HTTPS URLs).
for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_DATASETS_OFFLINE"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from loguru import logger  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from trilens.utils.config import Config, load_config  # noqa: E402
from trilens.utils.logs import setup_logging  # noqa: E402
from trilens.utils.provenance import stamp, write_json  # noqa: E402
from trilens.utils.seed import make_repeatable  # noqa: E402


def _say(text: str) -> None:
    enc = sys.stdout.encoding or "utf-8"  # Windows consoles may use a legacy code page without "→"
    sys.stdout.write(text.encode(enc, "replace").decode(enc) + "\n")


def _need(path: Path, hint: str) -> None:
    if not path.exists():
        raise SystemExit(f"missing {path}: run `{hint}` first")


def cmd_fetch(cfg: Config, args: argparse.Namespace) -> None:
    """Download pinned data and model weights (sha256-checked)."""
    from trilens.data.fetch import fetch_all, load_manifest

    _say(json.dumps(fetch_all(load_manifest(), args.only)))


def cmd_prepare(cfg: Config, args: argparse.Namespace) -> None:
    """Build windows, splits, ledger and string set from the raw downloads."""
    from trilens.data.prepare import prepare

    q = prepare(cfg)
    _say(f"prepare done: ledger {q['ledger']}, cleaning {q['cleaning']}")


def _ensure_prepared(cfg: Config) -> bool:
    """Run `prepare` when processed data is missing but the raw download exists (deterministic).

    The first `just demo` or `just evaluate` after `just install` therefore also builds the processed data.
    """
    if (cfg.paths.processed / "windows.parquet").exists():
        return True
    if not any(cfg.paths.raw_toniot.glob("Network_dataset_*.csv")):
        return False
    logger.info("processed data missing: running prepare first (same output as `just prepare`)")
    cmd_prepare(cfg, argparse.Namespace())
    return True


def cmd_samples(cfg: Config, args: argparse.Namespace) -> None:
    """Rebuild demo inputs (validation windows as native Zeek logs)."""
    from trilens.data.samples import build_all, built

    if args.if_missing and built(cfg):
        return
    _need(cfg.paths.processed / "windows.parquet", "just train (prepare)")
    _say(f"samples written to {[str(p) for p in build_all(cfg)]}")


def cmd_train_scratch(cfg: Config, args: argparse.Namespace) -> None:
    """Train the conn Transformer from random init."""
    from trilens.models.train import train_conn

    _need(cfg.paths.processed / "windows.parquet", "just prepare")
    _say(f"released {train_conn(cfg, args.epochs)}")


def cmd_train_finetune(cfg: Config, args: argparse.Namespace) -> None:
    """Fine-tune ModernBERT-base with LoRA on the ledgered string set."""
    from trilens.models.train import train_text

    _need(cfg.finetune.base_dir / "model.safetensors", "just install")
    _say(f"released {train_text(cfg, args.epochs)}")


def cmd_thresholds(cfg: Config, args: argparse.Namespace) -> None:
    """Fit the temperature and choose theta / tau_m / tau_s on validation."""
    from trilens.pipeline.triage import select_thresholds

    th = select_thresholds(cfg)
    _say(f"T={th.temperature:.3f} theta={th.theta:.4f} tau_m={th.tau_m:.4f} tau_s={th.tau_s:.4f} validation={th.validation}")


def cmd_evaluate(cfg: Config, args: argparse.Namespace) -> None:
    """Score every system on report_test; write outputs/eval and outputs/figures."""
    from trilens.evaluation.evaluate import evaluate

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    evaluate(cfg)
    _say((cfg.paths.outputs / "eval" / "results_table.md").read_text(encoding="utf-8"))


def cmd_demo(cfg: Config, args: argparse.Namespace) -> None:
    """Raw Zeek logs -> validated verdicts (outputs/demo)."""
    from trilens.pipeline.demo import run_demo

    _need(cfg.pipeline.thresholds_file, "just train")
    _need(cfg.finetune.base_dir / "model.safetensors", "just install")
    from trilens.data.samples import build_all, built

    if not args.inputs and not built(cfg):
        if _ensure_prepared(cfg):
            build_all(cfg)
        else:
            logger.warning("no processed data: demo runs on the committed malformed samples only")
    summary = run_demo(cfg, [Path(p) for p in args.inputs] or None)
    for item in summary.inputs:
        _say(f"\n{item.input}: {item.by_verdict}")
        for w in item.windows:
            truth = f"  (truth: {w.true_group})" if w.true_group else ""
            conf = "conf=-" if w.confidence is None else f"conf={w.confidence:.4f}"
            _say(f"  {w.window_id or '-':<28} {w.verdict:<14} {conf:<11} {','.join(w.reasons):<20} "
                 f"{w.family or w.detail or ''}{truth}")
    _say(f"\nverdicts: {cfg.paths.outputs / 'demo' / 'verdicts.jsonl'}")


def cmd_params(cfg: Config, args: argparse.Namespace) -> None:
    """Parameter table computed from the instantiated modules, checked against the course limits."""
    from trilens.models.params import check_limits, parameter_table

    table = parameter_table(cfg)
    out = cfg.paths.outputs / "params"
    out.mkdir(parents=True, exist_ok=True)
    table.write_csv(out / "parameter_table.csv")
    problems = check_limits(table)
    write_json(out / "parameter_check.json", stamp(cfg, violations=problems, rows=table.to_dicts()))
    _say(str(table))
    if problems:
        raise SystemExit(f"parameter limits violated: {problems}")


def cmd_feedback(cfg: Config, args: argparse.Namespace) -> None:
    """Record analyst feedback on an emitted verdict (mock review loop)."""
    from trilens.pipeline.feedback import record

    fb = record(cfg.paths.outputs / "demo" / "verdicts.jsonl", cfg.paths.outputs / "feedback" / "feedback.jsonl",
                args.verdict_id, args.action, args.analyst, args.family, args.note)
    _say(fb.model_dump_json())


def cmd_clean(cfg: Config, args: argparse.Namespace) -> None:
    """Delete rebuildable artefacts; committed evidence (outputs/, checkpoints/release/) is kept."""
    targets = [cfg.paths.logs, cfg.paths.processed, cfg.paths.samples / "zeek", cfg.paths.checkpoints / "conn",
               cfg.paths.checkpoints / "text", Path(".pytest_cache"), Path(".ruff_cache")]
    if args.all:
        targets += [cfg.paths.raw_toniot.parent, cfg.paths.models]
    targets += list(Path("src").rglob("__pycache__")) + list(Path("tests").rglob("__pycache__"))
    for t in targets:
        if t.exists():
            shutil.rmtree(t)
            _say(f"removed {t}")


COMMANDS = {
    "fetch": cmd_fetch, "prepare": cmd_prepare, "samples": cmd_samples, "train-scratch": cmd_train_scratch,
    "train-finetune": cmd_train_finetune, "thresholds": cmd_thresholds, "evaluate": cmd_evaluate, "demo": cmd_demo,
    "params": cmd_params, "feedback": cmd_feedback, "clean": cmd_clean,
}


def build_parser() -> argparse.ArgumentParser:
    """Argument parser with one subcommand per pipeline step."""
    p = argparse.ArgumentParser(prog="trilens", description=__doc__)
    p.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    p.add_argument("--log-level", default="INFO")
    sub = p.add_subparsers(dest="command", required=True)
    for name, fn in COMMANDS.items():
        sp = sub.add_parser(name, help=(fn.__doc__ or "").splitlines()[0])
        if name == "fetch":
            sp.add_argument("--only", nargs="*", help="manifest groups to fetch (default: all)")
        if name in ("train-scratch", "train-finetune"):
            sp.add_argument("--epochs", type=int, default=None, help="override the configured epoch count")
        if name == "samples":
            sp.add_argument("--if-missing", action="store_true")
        if name == "demo":
            sp.add_argument("inputs", nargs="*", help="Zeek log directories or conn logs (default: samples/)")
        if name == "feedback":
            sp.add_argument("verdict_id")
            sp.add_argument("--action", required=True, choices=["confirm", "reject", "relabel"])
            sp.add_argument("--analyst", required=True)
            sp.add_argument("--family")
            sp.add_argument("--note", default="")
        if name == "clean":
            sp.add_argument("--all", action="store_true", help="also delete raw downloads and model weights")
    return p


def main(argv: list[str] | None = None) -> None:
    """Entry point (`uv run trilens ...`)."""
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ValidationError as e:  # one line naming every bad field instead of a traceback
        logger.error(f"invalid config {args.config}: "
                     + "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))
        raise SystemExit(2) from None
    if args.command != "clean":
        setup_logging(cfg.paths.logs, args.command.replace("-", "_"), args.log_level)
        make_repeatable(cfg.seed, cfg.threads)
    try:
        COMMANDS[args.command](cfg, args)
    except SystemExit as e:  # guards (`_need`, limits) exit with a message: keep it in the log file too
        logger.bind(command=args.command, reason=str(e.code)).error("command stopped")
        raise
    except Exception:
        logger.bind(command=args.command).exception("command failed")
        raise
