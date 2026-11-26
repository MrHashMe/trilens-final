"""`trilens` command line: one subcommand per Justfile recipe step. Runtime is offline; only `fetch` uses the network."""

import os

# Local weights only: no Hugging Face Hub calls or telemetry at run time (`fetch` uses plain pinned HTTPS URLs).
for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "HF_DATASETS_OFFLINE"):
    os.environ.setdefault(_k, "1")

import argparse  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from collections.abc import Callable  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

from loguru import logger  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from trilens.utils.config import Config, load_config  # noqa: E402
from trilens.utils.logs import setup_logging  # noqa: E402
from trilens.utils.provenance import stamp, write_json  # noqa: E402
from trilens.utils.seed import make_repeatable  # noqa: E402


def _say(text: str) -> None:
    enc = sys.stdout.encoding or "utf-8"  # Windows consoles may use a legacy code page without "->"
    sys.stdout.write(text.encode(enc, "replace").decode(enc) + "\n")


def _need(path: Path, hint: str) -> None:
    if not path.exists():
        raise SystemExit(f"missing {path}: run `{hint}` first")


def _need_text_backbone(cfg: Config) -> None:
    """Verify local weights exist for the active production text backbone (MiniLM or ModernBERT)."""
    backbone = getattr(cfg.text, "production_backbone", "minilm") if hasattr(cfg, "text") else "modernbert"
    is_minilm = backbone == "minilm" and hasattr(cfg, "text")
    model_dir = cfg.text.model_dir if is_minilm else cfg.finetune.base_dir
    hint = "just install-runtime" if is_minilm else "just install"
    _need(model_dir / "model.safetensors", hint)


def _call_compat(fn: Callable[..., Any], cfg: Config, **kwargs: Any) -> Any:
    """Pass only keyword arguments accepted by ``fn`` so cross-role CLI wiring stays forward-compatible."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(cfg, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(cfg, **filtered)


def _with_seed(cfg: Config, args: argparse.Namespace) -> Config:
    seed = getattr(args, "seed", None)
    if seed is not None:
        make_repeatable(int(seed), cfg.threads)
        return cfg.model_copy(update={"seed": int(seed)})
    return cfg


def cmd_fetch(cfg: Config, args: argparse.Namespace) -> None:
    """Download pinned data and model weights (sha256-checked)."""
    from trilens.data.fetch import fetch_all, load_manifest

    try:
        res = fetch_all(
            load_manifest(),
            args.only,
            continue_on_error=bool(getattr(args, "continue_on_error", False)),
        )
    except ValueError as exc:
        raise SystemExit(f"fetch failed: {exc}") from None
    _say(json.dumps(res))


def cmd_prepare(cfg: Config, args: argparse.Namespace) -> None:
    """Build windows, 2D traffic images, splits, ledger and string set from raw downloads."""
    from trilens.data.prepare import prepare

    q = prepare(cfg)
    _say(f"prepare done: ledger {q['ledger']}, cleaning {q['cleaning']}")


def _ensure_prepared(cfg: Config) -> bool:
    """Run ``prepare`` when processed data is missing but raw TON_IoT exists (deterministic)."""
    if (cfg.paths.processed / "windows.parquet").exists():
        return True
    if not any(cfg.paths.raw_toniot.glob("Network_dataset_*.csv")):
        return False
    logger.info("processed data missing: running prepare first (same output as `just prepare`)")
    cmd_prepare(cfg, argparse.Namespace())
    return True


def cmd_samples(cfg: Config, args: argparse.Namespace) -> None:
    """Rebuild demo inputs (committed synthetic clinic suite or TON_IoT validation samples)."""
    from trilens.data.samples import build_all, built, generate_synthetic_demo

    if getattr(args, "synthetic", False):
        written = generate_synthetic_demo(cfg.paths.samples / "demo_synthetic")
        _say(f"synthetic demo samples written to {[str(p) for p in written]}")
        return
    if args.if_missing and built(cfg):
        return
    _need(cfg.paths.processed / "windows.parquet", "just train (prepare)")
    _say(f"samples written to {[str(p) for p in build_all(cfg)]}")


def cmd_train_tier1(cfg: Config, args: argparse.Namespace) -> None:
    """Train Tier-1 fast recall screener MLP on cheap window aggregates + periodicity."""
    from trilens.models import train as train_mod

    cfg = _with_seed(cfg, args)
    _need(cfg.paths.processed / "windows.parquet", "just prepare")
    _say(f"released {_call_compat(train_mod.train_tier1, cfg, epochs=args.epochs, seed=cfg.seed)}")


def cmd_train_ssl(cfg: Config, args: argparse.Namespace) -> None:
    """Run label-free Masked Event/Patch SSL pretraining on registered train windows."""
    from trilens.models.train import train_ssl

    cfg = _with_seed(cfg, args)
    _need(cfg.paths.processed / "windows.parquet", "just prepare")
    _say(
        f"ssl checkpoint {_call_compat(train_ssl, cfg, epochs=args.epochs, seed=cfg.seed, model_kind=args.kind)}"
    )


def cmd_train_scratch(cfg: Config, args: argparse.Namespace) -> None:
    """Train the ConnTransformer from scratch (or SSL checkpoint) with LA-CE + SupCon."""
    from trilens.models.train import train_conn

    cfg = _with_seed(cfg, args)
    _need(cfg.paths.processed / "windows.parquet", "just prepare")
    _say(f"released {_call_compat(train_conn, cfg, epochs=args.epochs, seed=cfg.seed)}")


def cmd_train_image(cfg: Config, args: argparse.Namespace) -> None:
    """Train Dual-Branch TrafficImageCNN (Modality 3) from scratch."""
    from trilens.models import train as train_mod

    cfg = _with_seed(cfg, args)
    _need(cfg.paths.processed / "windows.parquet", "just prepare")
    _say(f"released {_call_compat(train_mod.train_image, cfg, epochs=args.epochs, seed=cfg.seed)}")


def cmd_train_finetune(cfg: Config, args: argparse.Namespace) -> None:
    """Fine-tune the production text backbone (all-MiniLM-L6-v2) on the ledgered string + hard-negative corpus."""
    from trilens.models.train import train_text

    cfg = _with_seed(cfg, args)
    _need_text_backbone(cfg)
    _say(f"released {_call_compat(train_text, cfg, epochs=args.epochs, seed=cfg.seed)}")


def cmd_train_fusion(cfg: Config, args: argparse.Namespace) -> None:
    """Train Stage-2 frozen-encoder DecoupledFusionModule and Dual-Mode Deep kNN OOD bank."""
    from trilens.models import train as train_mod

    cfg = _with_seed(cfg, args)
    _need(cfg.paths.processed / "windows.parquet", "just prepare")
    _say(f"released {_call_compat(train_mod.train_fusion, cfg, epochs=args.epochs, seed=cfg.seed)}")


def cmd_train_multiseed(cfg: Config, args: argparse.Namespace) -> None:
    """Run all configured scratch seeds and text seeds and aggregate multiseed_summary.csv."""
    from trilens.models.train import train_multiseed

    _need(cfg.paths.processed / "windows.parquet", "just prepare")
    _need_text_backbone(cfg)
    res = train_multiseed(cfg)
    _say(f"multiseed complete: {res}")


def cmd_train_ofat(cfg: Config, args: argparse.Namespace) -> None:
    """Run logged One-Factor-at-a-Time (OFAT) sweeps on LOFO validation."""
    from trilens.models.train import run_ofat_sweeps

    cfg = _with_seed(cfg, args)
    _need(cfg.paths.processed / "windows.parquet", "just prepare")
    res = run_ofat_sweeps(cfg, seed=cfg.seed, include_text=not args.no_text)
    _say(f"ofat sweeps complete: { {k: str(v) for k, v in res.items()} }")


def cmd_train_ofat_multiseed(cfg: Config, args: argparse.Namespace) -> None:
    """Replicate top-4 Conn OFAT configs across 3 seeds strictly on train + val (never mutates release)."""
    from trilens.models.train import run_ofat_multiseed_top4

    _need(cfg.paths.processed / "windows.parquet", "just prepare")
    seeds = tuple(int(x.strip()) for x in str(args.seeds).split(",") if x.strip())
    out = run_ofat_multiseed_top4(cfg, seeds=seeds, conn_epochs=args.epochs)
    _say(f"ofat multiseed top-4 complete: {out}")


def cmd_build_index(cfg: Config, args: argparse.Namespace) -> None:
    """Build frozen all-MiniLM-L6-v2 cosine index over MITRE ATT&CK v19.2 techniques."""
    from trilens.retrieval.evidence import (
        EvidenceRetriever,
        build_index_from_config,
        evaluate_retrieval_benchmark,
    )

    _need(cfg.retrieval.model_dir / "model.safetensors", "just install-runtime")
    index_path = build_index_from_config(cfg)
    retriever = EvidenceRetriever(cfg.retrieval.model_dir, index_path, max_length=cfg.retrieval.max_length)
    bench = evaluate_retrieval_benchmark(retriever, k=cfg.retrieval.top_k)
    out = cfg.paths.outputs / "eval" / "retrieval_eval.json"
    write_json(
        out, stamp(cfg, **{k: v for k, v in bench.items() if k != "details"}, details=bench["details"])
    )
    _say(
        f"built {index_path}: Hit@{bench['k']}={bench['hit_at_k']:.4f} MRR@{bench['k']}={bench['mrr_at_k']:.4f}"
    )


def cmd_thresholds(cfg: Config, args: argparse.Namespace) -> None:
    """Fit sign-verified calibration and choose LOFO operating thresholds on validation only."""
    from trilens.pipeline.triage import select_thresholds

    th = select_thresholds(cfg)
    _say(f"thresholds selected: theta={th.theta:.4f} tau_m={th.tau_m:.4f} validation={th.validation}")


def cmd_evaluate_core(cfg: Config, args: argparse.Namespace) -> None:
    """Score every system on report_test (opt-in --repro-sealed replays frozen sealed receipt)."""
    from trilens.evaluation.evaluate import evaluate

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    evaluate(cfg, refresh_sealed=bool(getattr(args, "repro_sealed", False)))
    table = cfg.paths.outputs / "eval" / "results_table.md"
    if table.exists():
        _say(table.read_text(encoding="utf-8"))


def cmd_evaluate_all(cfg: Config, args: argparse.Namespace) -> None:
    """Cached single-process full evaluation suite (zero sealed reads unless --repro-sealed)."""
    from trilens.evaluation import evaluate as eval_mod

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    res = _call_compat(
        eval_mod.evaluate_all,
        cfg,
        skip_figures=bool(getattr(args, "skip_figures", False)),
        repro_sealed=bool(getattr(args, "repro_sealed", False)),
        full_rebuild=bool(getattr(args, "full_rebuild", False)),
    )
    _say(f"evaluate-all complete: {list(res.keys()) if isinstance(res, dict) else res}")


def cmd_matched_budget(cfg: Config, args: argparse.Namespace) -> None:
    """Run matched-FPR operating curves and exact S1 cost decomposition (outputs/eval/matched_workload.json)."""
    from trilens.evaluation.matched_budget import run_matched_budget_and_cost_decomp

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    mw, cd = run_matched_budget_and_cost_decomp(cfg)
    tri_s1 = (cd.get("trilens_shipped") or {}).get("total_s1_cost") if isinstance(cd, dict) else None
    _say(f"matched-budget complete: rows={len(mw.get('rows', []))}, total_s1={tri_s1}")


def cmd_refit_ablations(cfg: Config, args: argparse.Namespace) -> None:
    """Run 7-subset x 5-seed refit modality ablations and exact Shapley values (requires multiseed checkpoints)."""
    from trilens.evaluation.refit_ablations import run_refit_modality_ablations

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    res = run_refit_modality_ablations(cfg)
    _say(f"refit-ablations complete: {len(res.get('summary_rows', []))} summary rows")


def cmd_multiseed_eval(cfg: Config, args: argparse.Namespace) -> None:
    """Run 5-seed full-pipeline evaluation and host-grouped CV audit (requires multiseed checkpoints)."""
    from trilens.evaluation.multiseed_eval import run_multiseed_pipeline_and_h2

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    res = run_multiseed_pipeline_and_h2(cfg)
    _say(f"multiseed-eval complete: keys={list(res.keys())}")


def cmd_forensic_audits(cfg: Config, args: argparse.Namespace) -> None:
    """Run non-sealed forensic audits (H4, H6, H7, H8, H12, clinic prevalence, sparse-discount ablation)."""
    from trilens.evaluation.forensic_audits import run_forensic_audits

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    fa, h4, h12 = run_forensic_audits(cfg)
    _say(f"forensic-audits complete: sections={len(fa)}, text_audit_keys={len(h4)}, near_dup_keys={len(h12)}")


def cmd_fair_fusion(cfg: Config, args: argparse.Namespace) -> None:
    """Run same-budget fair model comparison and selective multimodal switch study (zero sealed reads)."""
    from trilens.evaluation.fair_comparison import run_fair_fusion_and_switch

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    res = run_fair_fusion_and_switch(cfg)
    _say(f"fair-fusion complete: {res.get('defense_conclusion', {}).get('summary', '')}")


def _resolve_release_lofo_paths(cfg: Config) -> tuple[Path, Path, Path, Path | None]:
    """Resolve released conn, image, text, and optional tier1 paths from checkpoints/release/manifest.json."""
    from trilens.utils.provenance import ReleaseManifest

    rel = cfg.paths.checkpoints / "release"
    manifest_path = rel / "manifest.json"
    _need(manifest_path, "just train")
    manifest = ReleaseManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if manifest.conn is None or manifest.image is None or manifest.text is None:
        raise SystemExit(f"incomplete release manifest in {manifest_path}: run `just train-release` first")
    conn_f = next((f for f in manifest.conn.files if f.file.endswith(".safetensors")), None)
    img_f = next((f for f in manifest.image.files if f.file.endswith(".safetensors")), None)
    if conn_f is None or img_f is None:
        raise SystemExit(f"missing conn/image safetensors in {manifest_path}: run `just train-release` first")
    conn_ckpt = rel / conn_f.file
    img_ckpt = rel / img_f.file
    adapter_f = next((f for f in manifest.text.files if f.file.endswith("adapter_model.safetensors")), None)
    text_sf = next((f for f in manifest.text.files if f.file.endswith(".safetensors")), None)
    text_path = (
        (rel / "text")
        if adapter_f is not None
        else (rel / text_sf.file if text_sf is not None else rel / "text")
    )
    tier1_ckpt: Path | None = None
    if manifest.tier1 is not None:
        t1_f = next((f for f in manifest.tier1.files if f.file.endswith(".safetensors")), None)
        if t1_f is not None and (rel / t1_f.file).is_file():
            tier1_ckpt = rel / t1_f.file
    _need(conn_ckpt, "just train-release")
    _need(img_ckpt, "just train-release")
    _need(text_path, "just train-release")
    return conn_ckpt, img_ckpt, text_path, tier1_ckpt


def cmd_lofo_gate(cfg: Config, args: argparse.Namespace) -> None:
    """Run Leave-One-Family-Out (LOFO) validation and Gate G1 threshold transfer audit."""
    from trilens.models.train import run_lofo_and_gate_g1

    cfg = _with_seed(cfg, args)
    _need(cfg.paths.processed / "windows.parquet", "just prepare")
    conn_ckpt, img_ckpt, text_path, tier1_ckpt = _resolve_release_lofo_paths(cfg)
    res = run_lofo_and_gate_g1(
        cfg,
        conn_full_ckpt=conn_ckpt,
        image_full_ckpt=img_ckpt,
        text_adapter_dir=text_path,
        tier1_full_ckpt=tier1_ckpt,
        seed=cfg.seed,
    )
    _say(f"lofo-gate complete: {list(res.keys()) if isinstance(res, dict) else res}")


def cmd_evaluate_final(cfg: Config, args: argparse.Namespace) -> None:
    """One-time single-process frozen evaluation of sealed_test + UWF-ZeekData24 (TRILENS_UNSEAL=final-test)."""
    from trilens.evaluation import evaluate as eval_mod

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    eval_mod.evaluate_final(cfg)
    _say("evaluate-final complete; sealed_receipt.json written")


def cmd_compare(cfg: Config, args: argparse.Namespace) -> None:
    """Run TriLens vs HGB and naive baselines side-by-side."""
    from trilens.evaluation.compare import run_compare

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    run_compare(cfg)
    table = cfg.paths.outputs / "eval" / "results_table.md"
    if table.exists():
        _say(table.read_text(encoding="utf-8"))


def cmd_ablations(cfg: Config, args: argparse.Namespace) -> None:
    """Run systematic ablation suite A0-A11 and write outputs/eval/ablations.csv."""
    from trilens.evaluation import ablations as abl_mod

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    res = abl_mod.run_ablations(cfg)
    _say(f"ablations complete: {res}")


def cmd_robustness(cfg: Config, args: argparse.Namespace) -> None:
    """Run 6-stress x 5-level robustness suite R1-R6 and write outputs/eval/robustness.csv."""
    from trilens.evaluation import robustness as rob_mod

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    res = rob_mod.run_robustness(cfg)
    _say(f"robustness complete: {res}")


def cmd_monitor_sim(cfg: Config, args: argparse.Namespace) -> None:
    """Run the 3-regime 6-signal monitoring drift simulation (outputs/monitoring/drift_simulation.json)."""
    from trilens.monitoring.monitor import run_drift_simulation

    res = run_drift_simulation(cfg)
    _say(
        f"monitor-sim done: max_detection_latency={res.max_shift_detection_latency} windows "
        f"(passed_sla={res.passed_sla})"
    )


def cmd_probes(cfg: Config, args: argparse.Namespace) -> None:
    """Run hypothesis-driven explainability probes X1-X6 + ConnTransformer probe X7."""
    from trilens.evaluation import probes as prb_mod

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    res = prb_mod.run_probes(cfg)
    _say(f"probes complete: {res}")


def cmd_efficiency(cfg: Config, args: argparse.Namespace) -> None:
    """Run latency, memory, and quality-vs-cost Pareto efficiency study (outputs/eval/efficiency.csv)."""
    from trilens.evaluation import efficiency as eff_mod

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    res = eff_mod.run_efficiency(cfg)
    _say(f"efficiency complete: {res}")


def cmd_failure_taxonomy(cfg: Config, args: argparse.Namespace) -> None:
    """Generate automated error taxonomy with exact counts (outputs/eval/failure_taxonomy.csv)."""
    from trilens.evaluation.failure_analysis import run_failure_taxonomy

    _need(cfg.pipeline.thresholds_file, "just train")
    if not _ensure_prepared(cfg):
        raise SystemExit("raw data missing: run `just install` first")
    include_sealed = bool(getattr(args, "include_sealed", False))
    res = run_failure_taxonomy(cfg, include_sealed=include_sealed)
    _say(f"failure taxonomy complete: {res}")


def cmd_render_figures(cfg: Config, args: argparse.Namespace) -> None:
    """Regenerate all compact multi-panel figures for docs/final_report.md."""
    from trilens.evaluation import figures as fig_mod

    res = fig_mod.render_all_figures(cfg)
    _say(f"figures rendered: {res}")


def _format_window_signal(w: Any) -> str:
    """Format strictly separated terminal score token (``p=``, ``t1=``, ``prio=``, ``rule=``, or ``score=-``)."""
    if w.verdict == "cannot_assess":
        return "score=-"
    if "tier0_rule" in w.reasons or getattr(w, "rule_evidence", None):
        re_txt = getattr(w, "rule_evidence", None) or ""
        rule_id = re_txt.split(" (", 1)[0].split(" \u2014", 1)[0].split(" -", 1)[0].strip() or "tier0"
        return f"rule={rule_id}"
    if "tier1_filtered" in w.reasons or getattr(w, "score_origin", "") == "tier1_screen":
        val = w.confidence
        return "t1=-" if val is None else f"t1={val:.4f}"
    if w.verdict == "anomalous":
        val = getattr(w, "review_priority", None)
        if val is None:
            val = w.confidence
        return "prio=-" if val is None else f"prio={val:.4f}"
    val = getattr(w, "class_probability", None)
    if val is None:
        val = w.confidence
    return "p=-" if val is None else f"p={val:.4f}"


def _print_summary(summary: Any, out_jsonl: Path) -> None:
    for item in summary.inputs:
        _say(f"\n{item.input}: {item.by_verdict}")
        for w in item.windows:
            sig = _format_window_signal(w)
            extras: list[str] = []
            body = w.family or w.detail or ""
            if body:
                extras.append(body)
            lf = getattr(w, "likely_family", None)
            if lf and lf != w.family:
                lf_p = getattr(w, "likely_family_prob", None)
                extras.append(
                    f"likely_family={lf}({lf_p:.2f})" if lf_p is not None else f"likely_family={lf}"
                )
            if getattr(w, "events_subsampled", False):
                extras.append("[subsampled]")
            if dn := getattr(w, "dissent_note", None):
                extras.append(f"[dissent: {dn}]")
            if w.true_group:
                extras.append(f"(truth: {w.true_group})")
            tail = "  ".join(extras)
            _say(
                f"  {w.window_id or '-':<28} {w.verdict:<14} {sig:<13} {','.join(w.reasons):<20} {tail}".rstrip()
            )
    _say(f"\nverdicts: {out_jsonl}")


def cmd_demo(cfg: Config, args: argparse.Namespace) -> None:
    """Raw Zeek logs -> validated v1.0 verdicts (outputs/demo/ or --out) on committed synthetic clinic samples."""
    from trilens.pipeline.demo import run_demo

    policy = str(getattr(args, "policy", "full") or "full")
    sensor_id = str(getattr(args, "sensor_id", "") or "").strip()
    disable_text = bool(getattr(args, "disable_text", False))
    pseudonymize_ips = bool(getattr(args, "pseudonymize_ips", False))
    _need(cfg.pipeline.thresholds_file, "just train")
    if not disable_text and policy != "conn_only":
        _need_text_backbone(cfg)
    inputs = [Path(p) for p in getattr(args, "inputs", [])] or None
    out_dir = Path(args.out) if getattr(args, "out", "") else (cfg.paths.outputs / "demo")
    demo_kw: dict[str, Any] = {"out_dir": out_dir}
    if disable_text:
        demo_kw["disable_text"] = True
    if pseudonymize_ips:
        demo_kw["pseudonymize_ips"] = True
    if policy != "full":
        demo_kw["policy"] = policy
    if sensor_id:
        demo_kw["sensor_id"] = sensor_id
    try:
        summary = run_demo(cfg, inputs, **demo_kw)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"demo failed: {exc}") from None
    _print_summary(summary, out_dir / "verdicts.jsonl")


def cmd_demo_ui(cfg: Config, args: argparse.Namespace) -> None:
    """Launch the lean single-page Streamlit triage dashboard locally."""
    from trilens.ui.app import launch_ui

    _need(cfg.pipeline.thresholds_file, "just train")
    _need_text_backbone(cfg)
    launch_ui(port=args.port)


def cmd_predict(cfg: Config, args: argparse.Namespace) -> None:
    """Score any unseen Zeek log file or folder strictly offline -> verdicts.jsonl + summary.json + manifest.json."""
    from trilens.pipeline.demo import parse_local_nets, run_predict

    policy = str(getattr(args, "policy", "full") or "full")
    sensor_id = str(getattr(args, "sensor_id", "") or "").strip()
    disable_text = bool(getattr(args, "disable_text", False))
    pseudonymize_ips = bool(getattr(args, "pseudonymize_ips", False))
    _need(cfg.pipeline.thresholds_file, "just train")
    if not disable_text and policy != "conn_only":
        _need_text_backbone(cfg)
    if args.local_nets:
        try:
            parse_local_nets(args.local_nets, cfg.data.local_networks)
        except ValueError as exc:
            raise SystemExit(f"invalid --local-nets: {exc}") from None
    target = Path(args.dir)
    out_dir = Path(args.out) if args.out else (cfg.paths.outputs / "predict")
    pred_kw: dict[str, Any] = {
        "local_nets": args.local_nets or None,
        "out_dir": out_dir,
        "disable_text": disable_text,
    }
    if pseudonymize_ips:
        pred_kw["pseudonymize_ips"] = True
    if policy != "full":
        pred_kw["policy"] = policy
    if sensor_id:
        pred_kw["sensor_id"] = sensor_id
    try:
        summary = run_predict(target, cfg, **pred_kw)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"predict failed: {exc}") from None
    _print_summary(summary, out_dir / "verdicts.jsonl")
    if getattr(args, "strict_exit", False):
        scored = sum(v for item in summary.inputs for k, v in item.by_verdict.items() if k != "cannot_assess")
        if scored == 0:
            raise SystemExit(3)


def cmd_calibrate_site(cfg: Config, args: argparse.Namespace) -> None:
    """Label-free site onboarding: calibrate monitoring baseline on a benign Zeek directory."""
    from trilens.pipeline.demo import parse_local_nets, run_calibrate_site

    _need(cfg.pipeline.thresholds_file, "just train")
    _need_text_backbone(cfg)
    if args.local_nets:
        try:
            parse_local_nets(args.local_nets, cfg.data.local_networks)
        except ValueError as exc:
            raise SystemExit(f"invalid --local-nets: {exc}") from None
    out_path = Path(args.out) if args.out else cfg.monitoring.baseline_file
    sensor_id = str(getattr(args, "sensor_id", "") or "").strip()
    cal_kw: dict[str, Any] = {"local_nets": args.local_nets or None, "out_path": out_path}
    if sensor_id:
        cal_kw["sensor_id"] = sensor_id
    try:
        bl = run_calibrate_site(Path(args.dir), cfg, **cal_kw)
    except (ValidationError, ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"calibrate-site failed: {exc}") from None
    _say(
        f"calibrated site baseline at {out_path}: n_windows={bl.n_windows}, "
        f"string_rate={bl.baseline_string_rate:.3f}, latency_p95={bl.baseline_latency_p95_ms:.1f} ms"
    )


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
    """Record validated analyst feedback (confirm / reject / relabel) into outputs/feedback/feedback.jsonl."""
    from trilens.pipeline.feedback import record

    verdicts_file = Path(args.verdicts) if args.verdicts else (cfg.paths.outputs / "demo" / "verdicts.jsonl")
    sensor_id = str(getattr(args, "sensor_id", "") or "").strip() or None
    disposition = str(getattr(args, "disposition", "") or "").strip()
    try:
        fb = record(
            verdicts=verdicts_file if verdicts_file.exists() else None,
            out=cfg.paths.outputs / "feedback" / "feedback.jsonl",
            verdict_id=args.verdict_id,
            action=args.action,
            analyst=args.analyst,
            corrected_label=args.label or args.family,
            corrected_tactic=args.tactic,
            reason_text=args.note,
            sensor_id=sensor_id,
            disposition=disposition,
        )
    except (ValidationError, ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"feedback failed: {exc}") from None
    _say(fb.model_dump_json())


def cmd_feedback_retrain(cfg: Config, args: argparse.Namespace) -> None:
    """Run bounded reservoir retraining simulation (<=400 cap; never mutates release checkpoints)."""
    from trilens.pipeline.feedback import simulate_retrain

    if not args.simulate:
        raise SystemExit(
            "online checkpoint mutation is disabled; pass `--simulate` for bounded reservoir simulation"
        )
    fb_file = Path(args.feedback_file) if args.feedback_file else None
    try:
        rep = simulate_retrain(cfg, feedback_path=fb_file)
    except (ValidationError, ValueError, KeyError, OSError) as exc:
        raise SystemExit(f"feedback-retrain failed: {exc}") from None
    _say(rep.model_dump_json())


def cmd_clean(cfg: Config, args: argparse.Namespace) -> None:
    """Delete rebuildable artefacts; committed evidence (outputs/, checkpoints/release/, checkpoints/ablations/) is kept."""
    protected_ckpts = {"release", "ablations"}
    temp_ckpts = (
        [
            p
            for pat in ("*_s*", "sweep_*", "lofo_*")
            for p in sorted(cfg.paths.checkpoints.glob(pat))
            if p.name not in protected_ckpts
        ]
        if cfg.paths.checkpoints.is_dir()
        else []
    )
    targets = [
        cfg.paths.logs,
        cfg.paths.processed,
        cfg.paths.samples / "zeek",
        cfg.paths.checkpoints / "conn",
        cfg.paths.checkpoints / "text",
        cfg.paths.checkpoints / "image",
        cfg.paths.checkpoints / "fusion",
        cfg.paths.checkpoints / "tier1",
        cfg.paths.checkpoints / "ssl",
        *temp_ckpts,
        Path(".pytest_cache"),
        Path(".ruff_cache"),
    ]
    if args.all:
        targets += [cfg.paths.raw_toniot.parent, cfg.paths.models]
    targets += list(Path("src").rglob("__pycache__")) + list(Path("tests").rglob("__pycache__"))
    for t in targets:
        if t.exists():
            shutil.rmtree(t)
            _say(f"removed {t}")


COMMANDS: dict[str, Callable[[Config, argparse.Namespace], None]] = {
    "fetch": cmd_fetch,
    "prepare": cmd_prepare,
    "samples": cmd_samples,
    "train-tier1": cmd_train_tier1,
    "train-ssl": cmd_train_ssl,
    "train-scratch": cmd_train_scratch,
    "train-image": cmd_train_image,
    "train-finetune": cmd_train_finetune,
    "train-fusion": cmd_train_fusion,
    "train-multiseed": cmd_train_multiseed,
    "train-ofat": cmd_train_ofat,
    "train-ofat-multiseed": cmd_train_ofat_multiseed,
    "build-index": cmd_build_index,
    "thresholds": cmd_thresholds,
    "params": cmd_params,
    "evaluate": cmd_evaluate_core,
    "evaluate-core": cmd_evaluate_core,
    "evaluate-all": cmd_evaluate_all,
    "evaluate-final": cmd_evaluate_final,
    "matched-budget": cmd_matched_budget,
    "refit-ablations": cmd_refit_ablations,
    "multiseed-eval": cmd_multiseed_eval,
    "forensic-audits": cmd_forensic_audits,
    "fair-fusion": cmd_fair_fusion,
    "lofo-gate": cmd_lofo_gate,
    "compare": cmd_compare,
    "ablations": cmd_ablations,
    "robustness": cmd_robustness,
    "monitor-sim": cmd_monitor_sim,
    "probes": cmd_probes,
    "efficiency": cmd_efficiency,
    "failure-taxonomy": cmd_failure_taxonomy,
    "render-figures": cmd_render_figures,
    "predict": cmd_predict,
    "calibrate-site": cmd_calibrate_site,
    "demo": cmd_demo,
    "demo-cli": cmd_demo,
    "demo-ui": cmd_demo_ui,
    "feedback": cmd_feedback,
    "feedback-retrain": cmd_feedback_retrain,
    "clean": cmd_clean,
}

_TRAIN_CMDS = {"train-tier1", "train-ssl", "train-scratch", "train-image", "train-finetune", "train-fusion"}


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
            sp.add_argument(
                "--continue-on-error",
                action="store_true",
                help="continue fetching remaining groups if one host fails",
            )
        if name in _TRAIN_CMDS or name == "lofo-gate":
            if name in _TRAIN_CMDS:
                sp.add_argument(
                    "--epochs", type=int, default=None, help="override the configured epoch count"
                )
            sp.add_argument("--seed", type=int, default=None, help="override the configured random seed")
        if name == "train-ssl":
            sp.add_argument(
                "--kind", default="conn", choices=["conn", "image"], help="modality for SSL pretraining"
            )
        if name == "train-ofat":
            sp.add_argument("--seed", type=int, default=None, help="override the configured random seed")
            sp.add_argument("--no-text", action="store_true", help="skip ModernBERT+LoRA OFAT sweeps")
        if name == "train-ofat-multiseed":
            sp.add_argument(
                "--seeds", default="7,42,101", help="comma-separated seeds for top-4 OFAT replication"
            )
            sp.add_argument("--epochs", type=int, default=None, help="override matched epoch budget")
        if name in ("evaluate", "evaluate-core"):
            sp.add_argument(
                "--repro-sealed",
                action="store_true",
                help="replay frozen sealed_test + UWF using the verified sealed receipt",
            )
        if name == "evaluate-all":
            sp.add_argument("--skip-figures", action="store_true", help="skip matplotlib figure rendering")
            sp.add_argument(
                "--repro-sealed",
                action="store_true",
                help="replay frozen sealed_test + UWF using the verified sealed receipt",
            )
            sp.add_argument(
                "--full-rebuild",
                action="store_true",
                help="recompute 5-seed refit ablations, multiseed pipeline, and 3-fold host-disjoint from scratch",
            )
        if name == "samples":
            sp.add_argument("--if-missing", action="store_true")
            sp.add_argument(
                "--synthetic", action="store_true", help="regenerate committed samples/demo_synthetic/"
            )
        if name == "failure-taxonomy":
            sp.add_argument(
                "--include-sealed",
                action="store_true",
                help="opt-in frozen replay of sealed_test (default: False, reuses committed sealed rows)",
            )
        if name in ("demo", "demo-cli"):
            sp.add_argument(
                "inputs", nargs="*", help="Zeek log directories or conn logs (default: synthetic samples)"
            )
            sp.add_argument("--out", default="", help="optional output directory (default: outputs/demo)")
            sp.add_argument(
                "--policy",
                default="full",
                choices=["full", "conn_only"],
                help="inference model policy: full tri-modal cascade or validation-tuned 256-d Connection-only + kNN",
            )
            sp.add_argument(
                "--sensor-id",
                default="",
                help="stable logical sensor namespace (never absolute OS path) for deterministic case IDs",
            )
            sp.add_argument(
                "--disable-text",
                action="store_true",
                help="diagnostic ablation toggle: disable Modality-2 text scoring & string disagreement (default: False)",
            )
            sp.add_argument(
                "--pseudonymize-ips",
                action="store_true",
                help="output-only display pseudonymization: map host IPs to keyed SHA-256 host-<8hex> (zero model impact)",
            )
        if name == "demo-ui":
            sp.add_argument("--port", type=int, default=8501, help="local port for Streamlit UI")
        if name == "predict":
            sp.add_argument(
                "dir", help="Zeek log directory, parent directory of captures, or single conn log"
            )
            sp.add_argument(
                "--local-nets",
                nargs="?",
                const="",
                default="",
                help="comma-separated local CIDRs overriding config",
            )
            sp.add_argument(
                "--out", default="", help="output directory for verdicts.jsonl, summary.json, manifest.json"
            )
            sp.add_argument(
                "--policy",
                default="full",
                choices=["full", "conn_only"],
                help="inference model policy: full tri-modal cascade or validation-tuned 256-d Connection-only + kNN",
            )
            sp.add_argument(
                "--sensor-id",
                default="",
                help="stable logical sensor namespace (never absolute OS path) for deterministic case IDs",
            )
            sp.add_argument(
                "--strict-exit",
                action="store_true",
                help="exit with code 3 when zero windows could be scored (all inputs returned cannot_assess)",
            )
            sp.add_argument(
                "--disable-text",
                action="store_true",
                help="diagnostic ablation toggle: disable Modality-2 text scoring & string disagreement (default: False)",
            )
            sp.add_argument(
                "--pseudonymize-ips",
                action="store_true",
                help="output-only display pseudonymization: map host IPs to keyed SHA-256 host-<8hex> (zero model impact)",
            )
        if name == "calibrate-site":
            sp.add_argument("dir", help="folder of benign site Zeek logs")
            sp.add_argument(
                "--local-nets",
                nargs="?",
                const="",
                default="",
                help="comma-separated local CIDRs overriding config",
            )
            sp.add_argument("--out", default="", help="destination path for site_baseline.json")
            sp.add_argument(
                "--sensor-id",
                default="",
                help="stable logical sensor namespace for calibrated site capture",
            )
        if name == "feedback":
            sp.add_argument("verdict_id")
            sp.add_argument("--action", required=True, choices=["confirm", "reject", "relabel"])
            sp.add_argument("--analyst", default="analyst")
            sp.add_argument(
                "--label", default=None, help="corrected label (benign, TON_IoT family, unknown_new_family)"
            )
            sp.add_argument("--family", default=None, help="alias for --label")
            sp.add_argument("--tactic", default=None, help="optional MITRE ATT&CK tactic")
            sp.add_argument("--note", default="")
            sp.add_argument("--verdicts", default="", help="path to verdicts.jsonl for id verification")
            sp.add_argument("--sensor-id", default="", help="optional explicit logical sensor_id")
            sp.add_argument(
                "--disposition",
                default="",
                choices=[
                    "",
                    "confirmed_benign",
                    "confirmed_malicious_family",
                    "appropriate_referral_unresolved",
                    "corrected_benign",
                    "corrected_attack_family",
                ],
                help="optional explicit analyst disposition (auto-inferred from verdict when omitted)",
            )
        if name == "feedback-retrain":
            sp.add_argument(
                "--simulate", action="store_true", help="run bounded reservoir retrain simulation"
            )
            sp.add_argument("--feedback-file", default="", help="path to feedback.jsonl")
        if name == "clean":
            sp.add_argument("--all", action="store_true", help="also delete raw downloads and model weights")
    return p


def main(argv: list[str] | None = None) -> None:
    """Entry point (`uv run trilens ...`)."""
    args = build_parser().parse_args(argv)
    try:
        cfg = load_config(args.config)
    except ValidationError as e:  # one line naming every bad field instead of a traceback
        logger.error(
            f"invalid config {args.config}: "
            + "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors())
        )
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


if __name__ == "__main__":
    main()
