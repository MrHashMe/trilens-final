# TriLens Analyst Study Protocol (Pre-Registered)

**Study ID:** `TRILENS-STUDY-01`  
**Release:** `v1.4.2` (frozen `v1.2.0` weights)  
**Status:** Pre-registered protocol (human volunteer execution tracked strictly in `outputs/eval/analyst_study.csv`; zero fabricated participant entries).  
**Target Proposal Criterion:** Paired median triage time per host-window **halved** (`<= 0.50x`) using the TriLens dashboard compared to raw Zeek TSV inspection, without reducing triage accuracy (`acc_trilens >= acc_raw`), certified only when **`>= 5` complete volunteers** complete all 20 distinct trials (`protocol_complete`).

## 1. Participants & Privacy

- **Sample Size:** `N = 5` complete volunteer IT/security reviewers (graduate students or junior SOC/IT administrators matching our clinic persona Mariam; `protocol_complete` requires `>= 5` participants each completing `>= 10` distinct `raw_zeek` and `>= 10` distinct `trilens_ui` windows so a partial 6th dropout cannot invalidate 5 complete volunteers).
- **Anonymisation:** Participants are identified solely by opaque IDs `V1`–`V5` (regex `^V[1-9][0-9]*$`). Zero names, email addresses, IP addresses, or demographic PII are recorded in repository files, logs, or CSV exports.
- **Consent & Safety:** Voluntary 30-minute offline session using 100% synthetic clinic Zeek captures; no production or sensitive traffic is shown.

## 2. Experimental Design (Within-Subjects Counterbalanced Crossover)

Each participant triages **20 genuinely distinct single-window synthetic clinic captures** committed under `samples/study_cases/BlockA/CASE-01..10` and `samples/study_cases/BlockB/CASE-01..10` (20/20 unique SHA-256 hashes, 20/20 live-verified single-window verdicts against the released `v1.2.0` scorer), split into two difficulty-matched **10-window blocks (Block A and Block B)**:
- **Composition per 10-window block:**
  - `4` benign windows (including routine workstation/CDN traffic AND **1 live-verified benign PACS/DICOM TLS upload false positive per block** — `BlockA/CASE-05` and `BlockB/CASE-06` — where the released model genuinely emits `anomalous`, enabling honest measurement of automation bias and correct human overrides per Buçinca et al., 2021),
  - `3` known-family attacks (`malicious`),
  - `2` unseen/open-world escalations (`anomalous`),
  - `1` malformed/incomplete capture edge case (`cannot_assess`).
- **Strict Blinding & Counterbalancing (`tools/handoff/analyst_study_runner.py`):**
  - `V1, V3, V5`: Block A with **Raw Zeek TSVs** (`raw_zeek`) → Block B with **TriLens UI/summary** (`trilens_ui`).
  - `V2, V4`: Block A with **TriLens UI/summary** (`trilens_ui`) → Block B with **Raw Zeek TSVs** (`raw_zeek`).
  - The runner stages each capture into an opaque temporary directory with neutral labels (`CASE-01`..`CASE-10`), suppresses source paths and ground-truth hints (`0` leak tokens), starts `time.perf_counter()` only once blinded evidence is presented, and supports safe incremental resume without duplicate trials.
- **Warm-up:** 3-minute standardized walkthrough on 1 normal and 1 escalated window outside the 20 scored cases.

## 3. Task, Commands & Measurements

Run the blinded harness strictly offline (verify blinding first via `--dry-run-self-test` without writing to `outputs/eval/analyst_study.csv`):
```bash
uv run --locked python tools/handoff/analyst_study_runner.py --dry-run-self-test
uv run --locked python tools/handoff/analyst_study_runner.py --participant V1
uv run --locked python tools/handoff/analyst_study_runner.py --summary
```

For each host-window, the participant records:
1. **Triage Decision:** `normal` (clear), `malicious` (name family/tactic), `anomalous` (escalate to Tier-2 SOC), or `cannot_assess` (sensor/input issue).
2. **Elapsed Time (`seconds`):** Wall-clock seconds from evidence reveal to decision submission.
3. **Reliance & Feedback:** Model suggestion (`model_suggestion`), automation-bias failure (`incorrect_acceptance`), appropriate skepticism (`correct_human_override`), and optional UI feedback (`confirm`, `reject`, or `relabel` in `outputs/feedback/feedback.jsonl`).

## 4. Planned Analysis & 12-Column Output Schema (`outputs/eval/analyst_study.csv`)

Extended 12-column schema (backward-compatible with the core 8 columns in `tools/report/fill.py`):
`participant_id,block,condition,window_id,true_category,participant_decision,correct,elapsed_seconds,case_id,model_suggestion,incorrect_acceptance,correct_human_override`

Primary statistics reported honestly in `docs/final_report.md` §8 (via `tools/report/fill.py --final` and `tools/handoff/p0_student_wizard.py`):
- **Completion gate (`protocol_complete`):** `>= 5` complete volunteers (`>= 10` raw + `>= 10` UI distinct windows each); incomplete cohorts are reported candidly as `Incomplete (k/5 complete)`, never certified as `Met`.
- **Speed & accuracy:** Per-participant paired ratio of median triage time (`median(TriLens) / median(Raw Zeek)`) vs `<= 0.50x` target, paired accuracy preservation (`acc_ui >= acc_raw`), and unseen-attack escalation referral rate.
- **Human-AI reliance (Buçinca et al., 2021):** Total `incorrect_acceptance` and `correct_human_override` counts on AI-error trials (`BlockA/CASE-05`, `BlockB/CASE-06`).
- **Proposal target status:** `Met` (only when `protocol_complete` AND `ratio <= 0.50` AND `accuracy_preserved`), `Incomplete`, `Not met`, or `Not run` if unexecuted prior to submission.
