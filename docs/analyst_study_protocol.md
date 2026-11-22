# TriLens Analyst Study Protocol (Pre-Registered)

**Study ID:** `TRILENS-STUDY-01`  
**Status:** Pre-registered protocol (human volunteer execution tracked strictly in `outputs/eval/analyst_study.csv`; zero fabricated participant entries).  
**Target Proposal Criterion:** Paired median triage time per host-window **halved** using the TriLens dashboard compared to raw Zeek TSV inspection, without reducing triage accuracy.

## 1. Participants & Privacy

- **Sample Size:** `N = 5` volunteer IT/security reviewers (graduate students or junior SOC/IT administrators matching our clinic persona Mariam).
- **Anonymisation:** Participants are identified solely by opaque IDs `V1`–`V5`. Zero names, email addresses, IP addresses, or demographic PII are recorded in repository files, logs, or CSV exports.
- **Consent & Safety:** Voluntary 30-minute offline session using synthetic and validation-only Zeek logs; no production or sensitive traffic is shown.

## 2. Experimental Design (Within-Subjects Counterbalanced Crossover)

Each participant triages **20 host-windows** split into two difficulty-matched **10-window blocks (Block A and Block B)**:
- **Composition per 10-window block:** 4 routine benign windows (including CDN hash domains and mDNS noise), 3 known-family attacks (`scanning`, `password`, `dos`/`xss`), 2 unseen/open-world escalations (validation `injection` + synthetic 90±4s TLS 1.3 C2 DGA beacon), and 1 malformed/incomplete capture edge case.
- **Counterbalancing:**
  - `V1, V3, V5`: Block A with **Raw Zeek TSVs** → Block B with **TriLens UI** (`just demo`).
  - `V2, V4`: Block A with **TriLens UI** → Block B with **Raw Zeek TSVs**.
- **Warm-up:** 3-minute standardized walkthrough on 1 normal and 1 escalated window outside the 20 scored windows.

## 3. Task & Measurements

For each host-window, the participant records:
1. **Triage Decision:** `normal` (clear), `malicious` (name family/tactic), `anomalous` (escalate to Tier-2 SOC), or `cannot_assess` (sensor/input issue).
2. **Elapsed Time (`seconds`):** Wall-clock seconds from opening the window to submitting the verdict/feedback form.
3. **Feedback Action (TriLens condition):** `confirm`, `reject`, or `relabel` via the UI form (`outputs/feedback/feedback.jsonl`).

## 4. Planned Analysis & Output Schema (`outputs/eval/analyst_study.csv`)

Columns: `participant_id,block,condition,window_id,true_category,participant_decision,correct,elapsed_seconds`.

Primary statistics reported honestly in `docs/final_report.md` §8:
- Paired ratio of median triage time (`TriLens / Raw Zeek`) with bootstrap 95% CI.
- Paired triage accuracy (`Raw Zeek` vs `TriLens UI`) and per-condition unseen-attack escalation recall.
- Proposal target status (`met`, `partially met`, `not met`, or `[NOT RUN]` if not physically executed prior to submission).
