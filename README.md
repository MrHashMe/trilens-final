# TriLens

TriLens is an offline triage copilot for Tier-1 analysts at small organisations and MSSPs that collect Zeek logs but
have no 24/7 SOC. It labels each **five-minute host-window** as one of three verdicts:
- **normal**;
- **malicious**, with the attack family, ATT&CK tactic and evidence;
- **anomalous**, meaning abstain and escalate with a reason code.

Malformed or unsupported logs get **cannot_assess** with a reason. TriLens never crashes on them and never guesses.
The product claim ([proposal](docs/proposal.md) §2) is that disagreement between separately encoded views of the
same traffic is an explicit abstention signal that pushes unseen attack families into *anomalous*.

MAAI-7103-001 course project of Ahmed Alhashmi, Majed Zawbaa and Abdullah Alhamadi. This is the **intermediate
milestone**; the report is in [`docs/intermediate_report.md`](docs/intermediate_report.md). The graded commit is the
one tagged `intermediate-submission`; later final-stage work lives on other branches.

## Architecture (intermediate milestone)

```mermaid
flowchart LR
  Z[Zeek conn/dns/http/ssl logs<br/>TSV or JSON] --> V[validator<br/>Pydantic + column rules]
  V -->|malformed / empty / unsupported| CA[cannot_assess + reason]
  V --> W[5-min host-windows<br/>one featuriser for train, eval, demo]
  W --> T0[Tier 0 rules<br/>configs/rules.toml]
  W --> C[conn-sequence Transformer<br/>from scratch, 3.4M]
  W --> S[string view<br/>ModernBERT-base + LoRA, 151M]
  T0 --> D{decision rule<br/>thresholds from validation}
  C -->|temperature-scaled probs| D
  S -->|max string score, can only escalate| D
  D --> N[normal] & M[malicious + family + tactic] & A[anomalous + reason]
  M & A --> F[analyst feedback<br/>confirm / reject / relabel]
```

- **Learned parts:** the conn Transformer (`src/trilens/models/conn.py`) and the LoRA string classifier
  (`src/trilens/models/text.py`).
- **Deterministic parts:** the Tier-0 rules (`src/trilens/pipeline/rules.py`) and the decision rule
  (`src/trilens/pipeline/triage.py`), kept separate from the learned parts:
  - Tier 0 decides first.
  - A window is normal if P(normal) ≥ θ, unless the string view disagrees.
  - Otherwise it is malicious if the top attack-family probability is ≥ τ_m, and anomalous if not.
  - θ, τ_m, τ_s and the temperature are chosen on the validation split only and stored in `configs/thresholds.json`.
- **Typed stubs for final-stage parts** (`src/trilens/pipeline/stages.py`, `src/trilens/models/stubs.py`): Tier-1
  MLP, Edge-GNN graph view, fusion head with presence flags, kNN OOD, evidence retrieval and drift monitoring.

**What this milestone achieves:**
- One modality runs end to end: TON_IoT Zeek network records → windows → both trained models → validated verdicts.
- Both required models have real logged training runs, and the from-scratch model starts from random init.
- Evaluation on a held-out report split, with fair baselines, controls, cluster-bootstrap intervals and a
  calibration check.
- `just demo` turns native Zeek logs into Pydantic verdicts, with an abstention path and 12 malformed-input cases.

## Quick start

You need [uv](https://docs.astral.sh/uv/) (tested with 0.12.23) and [just](https://just.systems). If `just` is not
installed, `uvx --from rust-just just install` works; after that, `just` is also in the project's dev group
(`uv run just ...`). There is no system Python requirement: uv provisions Python 3.14. Everything runs on CPU.
- **Platforms.** Linux x86-64 was tested at commit 63b3c4f (clean-container check, see Reproducibility). Linux
  aarch64 and macOS 14 or later on Apple Silicon are lock-resolved (`required-environments` in `pyproject.toml`). At
  commit b864c2b, GitHub Actions ran `just install`, `just demo`, `just test` and `just lint` on an Apple Silicon
  macOS 14 runner (run 38888393477), and the lock-mode check (`uv sync --locked`, an import and forward pass,
  `just test` and `just lint`, without data) on Linux aarch64 (run 38888393329); both passed. Intel Macs and macOS 13 or older are not supported: torch 2.14.1 has only a
  `macosx_14_0_arm64` wheel. Linux needs glibc 2.28 or later (`manylinux_2_28` torch wheels; no musl/Alpine).
- **Memory.** `just evaluate` peaked at 5.7 GiB (6.1 GB) RSS in the clean-container check (it also prepared the
  data; `peak_rss_mb` 5810.7 in `outputs/fresh_clone/metrics.json`).

```bash
just install
```

```bash
just demo
```

- `just install` creates `.venv` from `uv.lock` (`uv sync --locked`).
- It then downloads the pinned data and ModernBERT-base weights (≈ 4 GB, sha256-checked, plain HTTPS, no login).
- `just demo` and `just evaluate` use the **committed release checkpoints** (`checkpoints/release/`), so no training
  is needed. Either one first builds the processed data if it is missing (`prepare`, ≈ 2 min), so the first
  `just demo` after `just install` also prepares the data.
- Hosts contacted (from `uv.lock` and `configs/artifacts.toml`):
  - packages: `pypi.org`, `files.pythonhosted.org`, `download.pytorch.org`, `download-r2.pytorch.org`;
  - data and weights: `huggingface.co`, `data.mendeley.com`, `raw.githubusercontent.com`, `tranco-list.eu`.
    Hugging Face and Mendeley may redirect to their own storage CDNs;
  - Python 3.14, if none is installed: `releases.astral.sh` (uv 0.12.23's download list).

| Recipe | What it does | Time (8-thread x86 CPU) |
|---|---|---|
| `just install` | `uv sync --locked`, then download and verify data and weights | download-bound (13 min in the clean-container check) |
| `just train` | prepare data → `train-scratch` (conn Transformer) → `train-finetune` (LoRA) → thresholds → parameter table. Replaces the release checkpoints | ≈ 35 min |
| `just evaluate` | Every reported number, on `report_test` → `outputs/eval/`, `outputs/figures/` | ≈ 2 min, plus prepare on first use (5 min in total in the container) |
| `just demo` | Raw Zeek logs → verdicts for validation-window samples and malformed inputs → `outputs/demo/` | < 1 min, plus prepare on first use (2 min in the container, where `just evaluate` had prepared the data) |
| `just test` | pytest. Data- and model-dependent tests skip when artefacts are absent | ≈ 1 min |
| `just lint` | ruff (docstrings, no `print`, no commented-out code) | seconds |
| `just clean` | Delete rebuildable artefacts. Keeps downloads, release checkpoints and committed evidence | seconds |

To run the demo on your own logs: `uv run --locked trilens demo path/to/zeek_dir`. The directory must contain
`conn.log` and may also hold dns, http and ssl logs, in TSV or JSON.

To record mock analyst feedback on a verdict:

```bash
uv run --locked trilens feedback <verdict_id> --action relabel --analyst A1 --family scanning --note "nmap sweep"
```

**Runtime is offline.** The CLI sets `HF_HUB_OFFLINE=1`, and only `just install` touches the network.

## Repository layout

| Path | Contents |
|---|---|
| `src/trilens/data/` | downloads (`fetch.py`), Zeek/TON_IoT adapters and validation (`zeek.py`), windows and features (`windows.py`), splits, ledger, string set, UWF loader (synthetic-tested only) |
| `src/trilens/models/` | conn Transformer, LoRA text model, training loops, parameter table, final-stage stubs (the rubric's `src/models/`, in the src layout) |
| `src/trilens/evaluation/` | metrics, baselines and controls, cluster bootstrap, calibration (ECE, reliability, temperature) |
| `src/trilens/pipeline/` | rules, decision rule and thresholds, verdict schema, demo, feedback, stage stubs |
| `src/trilens/utils/` | validated config (Pydantic, strict), logging (loguru), seeding, provenance |
| `configs/` | `default.toml` (all hyperparameters), `artifacts.toml` (pinned downloads), `rules.toml` (Tier 0), `thresholds.json` (written by `just train`) |
| `checkpoints/release/` | committed release weights and their sha256 manifest. Training writes gitignored per-evaluation checkpoints named `epochNN-valf1-X.safetensors` (conn) and `epochNN-stepNNNN-valauroc-X/` (LoRA); `manifest.json` → `selected_from` names the released one |
| `outputs/` | committed evidence: data quality, ledger, training curves and logs, the release runs' TensorBoard files (`outputs/training/tensorboard/`), metrics, calibration, demo verdicts, test-access log, the clean-container run (`outputs/fresh_clone/`) |
| `samples/malformed/` | 12 malformed or unsupported inputs and their expected structured responses |
| `tests/` | schemas, split integrity, forward shapes, decision rule, abstention, malformed input, parameter limits, the 10k ledger, demo-vs-evaluation parity |
| `docs/` | report, proposal, data card, decisions log, handoff |
| `tools/` | `report/fill.py` (copies every report number from `outputs/`), `fresh_clone.sh` (clean-container check: `demo`, `lock` or `full` mode); `_quarto.yml` at the root renders the report |

## Reproducibility

- **Seed and threads.** Seed 7 (Python, NumPy, torch) and 8 torch threads, both set in `configs/default.toml`.
- **Determinism.** Deterministic algorithms are requested.
- **Provenance.** Every output carries the git commit, config hash, library versions and platform.
- **Tolerance.** The same machine and thread count reproduce training exactly. On other CPUs or operating systems,
  BLAS kernels differ, so each reported metric is expected to reproduce within its 95% interval (D-REPRO).
- **Clean-container check.** `outputs/fresh_clone/run.log`: a Debian x86-64 container at commit 63b3c4f ran
  install, evaluate, demo, test and lint. Every quality metric (all but latency and run time) differs from the
  committed run by at most 1.6e-06; container p95 latency was 208 ms per window (`outputs/fresh_clone/metrics.json`,
  docs/handoff.md §3).
- **Report split vs final test.** This report scores only `report_test`. The final `sealed_test` split is never
  loaded at this stage.

## Data and licences

See [`docs/data_card.md`](docs/data_card.md).
- TON_IoT is academic-use only and is not re-hosted.
- The Tranco list `4672X` includes a CC BY-NC 4.0 input (Cloudflare Radar), so it is research use only.
- ModernBERT-base is Apache-2.0.
- Third-party attributions are in [`NOTICE`](NOTICE). The team has not chosen a code licence yet.
