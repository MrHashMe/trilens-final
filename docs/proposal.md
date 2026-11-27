# TriLens: open-world Zeek triage when connections, graphs and protocol strings disagree

**Team:** Ahmed Alhashmi, Majid BinZawbaa, Abdullah Alhamadi · MAAI-7103-001 Deep Learning – From Foundations to Application

**Overview.** TriLens, a local containerised triage copilot, labels each five-minute host-window (the unit used throughout) *normal*, *malicious* (with ATT&CK tactic and evidence) or *anomalous* (abstain and escalate with a reason). Sharpest claim: disagreement between three separately encoded views of the same traffic is an explicit abstention signal, pushing unseen attack families into *anomalous*.

## 1. The venture and its user

At 03:10 on a Friday, Mariam, the only security analyst at a 250-person clinic group running Zeek through Security Onion, opens 1,100 overnight alerts. Among them, a billing workstation has been opening a short TLS session to a never-seen, random-looking domain every 90 ± 4 seconds; no signature fires.

Today she pivots by hand across conn, dns and ssl logs, closing most alerts as benign; SOC analysts attribute most false positives to benign triggers, true alarms explained by legitimate activity (Alahmadi et al., USENIX Security 2022). Users: Tier-1 analysts at small organisations and MSSPs that collect Zeek but lack a 24/7 SOC.

**Experience.** *Onboarding:* point TriLens at existing Zeek logs; it validates schemas and runs a 24-hour, label-free "site calibration". *Normal use:* a local web dashboard queues host-windows by verdict with confidence, reason and evidence. *Failure and escalation:* malformed logs yield "cannot assess"; anomalies go to the analyst with the dissenting view. *Feedback:* confirm, reject or relabel with a reason, feeding bounded retraining.

**Why it could exist.** Network detection and response products are priced for large SOCs and usually ship telemetry to a cloud; TriLens sells MSSPs fewer, better-explained escalations per shift from one offline container (no runtime LLM or API calls; only one-time Hugging Face downloads).

## 2. The system concept

Five connected capabilities: (1) **intake and validation**; (2) **tri-view scoring** by a from-scratch fusion model; (3) **open-world triage** of calibrated probabilities, an OOD score and view disagreement via cost-aware thresholds; (4) **evidence**: records, strings and neighbours behind a verdict, ATT&CK text, a templated summary and a counterfactual hint; (5) **feedback and monitoring**.

**Modalities.** We count three modalities because the views fail differently: TLS 1.3 hides certificates and HTTP text but not timing; a scan spread thinly across hosts looks harmless per host yet fans out in the graph; a generated domain has ordinary bytes and timing but an unusual string. Conn sequences, the host graph and DNS/HTTP/TLS strings joined by `uid` are encoded separately and fused by a small Transformer whose per-view heads expose disagreement; a missing view becomes a learned "absent" token and is monitored.

**Pipeline:** Zeek logs → validator → Tier 0 rules → Tier 1 screener → Tier 2 tri-view model + OOD/disagreement → verdict → evidence → analyst → feedback store.

Tier 0 holds allowlists, known-bad indicators and Zeek notices, each rule traced to a failure seen in development. Tier 1, a from-scratch MLP on every record, is tuned for recall (≥0.99 on known attacks *and* a held-out validation family) so unknowns pass through; leakage is reported per tier. Tier 2 runs only on flagged windows, caching repeated-string embeddings. *Malicious* needs calibrated attack probability above τ_m, kNN OOD distance below λ and agreeing view heads; *normal* follows the analogous benign rule; all else is *anomalous*, with a reason code.

| Component | Role, view | Status | Params | Fine-tune items |
|---|---|---|---|---|
| Tier-1 MLP (64→512→256→1) | recall filter, conn | scratch | 0.16M | shared ≤10k windows |
| Sequence Transformer (4×256, FFN 1024, ≤512 events) | behaviour, conn | scratch, SSL-pretrained | 3.32M | ≤10k windows |
| Edge-GNN (E-GraphSAGE-style, 2×256) | structure, graph | scratch, SSL-pretrained | 0.15M | same windows |
| Fusion (2×256) + per-view heads | fusion, open-set | scratch | 1.89M | same windows |
| ModernBERT-base (likely) + LoRA (r=16, fused QKV) | strings, text | fine-tuned | 149M + 1.08M LoRA | ≤10k strings |
| all-MiniLM-L6-v2 | ATT&CK retrieval, text | frozen | 22.7M | 0 |
| *Stretch:* Toto-Open-Base-1.0 | rate-series residuals | frozen | 151M | 0 |
| **Totals** | | | scratch 5.52M (≤50M); pretrained incl. LoRA and frozen 172.8M, 323.8M with stretch (≤1B); largest 151M (≤200M) | |

Pretrained capacity goes to strings, where transfer is real: network foundation models consume packets, not Zeek records, and show anisotropy and weak context separation (Beltiukov et al., 2025), while compact LLM classifiers on Zeek logs did not beat XGBoost (Mehavilla et al., 2026).

**Runtime.** Containers on macOS get no Metal GPU passthrough, so the demo runs on ARM64 CPU (M5 Pro MacBook, 64 GB). Because Zeek writes conn records when connections end, near-real-time latency is timed per stage from record arrival (Tier 1) or window close (Tier 2) at 500 connections per second.

## 3. The data and learning plan

**Sources.** TriLens needs conn, dns, http and ssl records for the same sessions; a typical item is the workstation's 03:05–03:10 window: 268 connections, 37 DNS queries and 12 TLS handshakes to 19 peers, three to the beacon domain.

1. **TON_IoT network data (Moustafa, 2021):** Zeek-derived records with `dns_query`, `ssl_subject/issuer`, `http_uri` and `http_user_agent`, normal plus nine attack types; PCAPs and Zeek logs are published too.
2. **CIC-IDS2017:** PCAPs re-processed with Zeek; labels re-apply the corrected attack time frames and payload filter of Engelen et al. (2021), whose audit found flow-construction and labelling errors.
3. **UWF-ZeekData24 (CC-BY; Elam et al., 2025):** conn-only CSVs, 958,648 malicious records (90.88% credential access, 559 exfiltration) and a near-equal benign count; its metrics file dates all attacks to February–March 2024 and all benign records to October–November 2024, so period predicts the label, and it serves only as the hidden cross-dataset test, touched once.

Text fine-tuning adds benign domains from a Tranco list pinned by ID (one input ranking is CC BY-NC 4.0: research use only) and DGA/malicious-URL strings licensed for academic reuse. The sources jointly offer co-occurring views, whole families to hold out and an unseen network, as the leakage and OOD claims require.

**Splits** are time-ordered and host-disjoint. Two attack families per dataset (e.g. CIC botnet and infiltration; TON_IoT ransomware and backdoor) and at least one benign service never enter training; early blocks train and fine-tune, a later block tunes temperature, thresholds and λ, and the last block plus UWF-ZeekData24 is the final test.

**10k interpretation.** We read the cap as covering labelled, supervised items only: encoders pretrain self-supervised on unlabelled windows (masked-event modelling; GraphIDS-style masked reconstruction, Guerra et al., NeurIPS 2025), then train on ≤10,000 labelled host-windows; the text encoder sees ≤10,000 unique strings; feedback sets are reservoir-sampled to ≤10,000 (one item = one window or string).

**Cleaning and leakage.** IP addresses, identity ports, timestamps and `uid` are never inputs. We deduplicate floods, drop TON_IoT router/resolver flows mislabelled as attacks, split strings disjointly after counting distinct values per field, map labels to ATT&CK tactics and balance classes with sampling and a supervised-contrastive loss. Small families (CIC-IDS2017 has only dozens of infiltration flows; Engelen et al., 2021) get bootstrap intervals, and about 300 ambiguous windows are hand-labelled for failure analysis.

## 4. Scope, evidence, and success

**Deliverables:** the PyTorch container with all five capabilities, a wall-clock replay demo and a reproducibility package (hashed data manifests, seeds, Docker image, W&B training and hyper-parameter logs, incremental git history). **Excluded:** packet payloads, packet-level foundation models, capture on unauthorised networks, automated blocking. The scope fits three people in ten weeks, with the Toto view and split-conformal abstention as stretch; only MLOps practice carries over from MAAI7102.

| Measure | Baseline | Target |
|---|---|---|
| Known-class macro-F1 | LightGBM on window features | within 1 point |
| Unknown-to-normal leakage, held-out families | LightGBM + max-probability threshold: X% (week 3) | ≤X/2 at equal benign false-escalation rate (≤2%) |
| OOD AUROC, held-out families | energy score, single-view model | ≥0.90 |
| ECE after temperature scaling | uncalibrated model | ≤0.05 |
| Analyst triage time, 20 replayed windows | raw Zeek logs, 5 volunteers | halved at equal accuracy |
| Latency and memory, ARM64 container | week-1 benchmark | Tier 1 ≤50 ms; Tier 2 p95 ≤2 s; ≤8 GB |

Thresholds minimise expected cost under an escalations-per-shift cap (missed attack 50, benign sent to anomalous 2, false malicious alarm 1, attack sent to anomalous 0.5) and must beat LightGBM's cost; a sensitivity study varies the ratios, and reliability diagrams with ECE link calibration to cost.

**Investigations.** Ablations drop each view, the disagreement signal and SSL pretraining and compare LoRA with partial freezing; optimiser, augmentation, regularisation and class-weighting choices come from logged sweeps. Probes test modality use through dictionary-word DGA swaps at fixed timing, 0–30 s beacon jitter, low-and-slow scans, view dropout, truncated logs, IP renumbering (≤1% verdict flips) and counterfactuals, with benign update checks as hard negatives. Failure analysis runs by family, view availability and tier (Arp et al., 2022); an efficiency study compares quality per millisecond of MiniLM and int8 variants; monitoring tracks confidence, OOD rate, view availability, feedback errors and latency.

**References**
1. Alahmadi, Axon, Martinovic. 99% False Positives: A Qualitative Study of SOC Analysts' Perspectives on Security Alarms. USENIX Security 2022, pp. 2783–2800.
2. Arp et al. Dos and Don'ts of Machine Learning in Computer Security. USENIX Security 2022, pp. 3971–3988.
3. Beltiukov et al. Demystifying Network Foundation Models. NeurIPS 2025 (arXiv:2509.23089).
4. Elam, Mink, Bagui, Plenkers, Bagui. Introducing UWF-ZeekData24: An Enterprise MITRE ATT&CK Labeled Network Attack Traffic Dataset for Machine Learning/AI. Data 10(5):59, 2025, doi:10.3390/data10050059; data release and tactic-metrics file at datasets.uwf.edu.
5. Engelen, Rimmer, Joosen. Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study. IEEE Security and Privacy Workshops (SPW) 2021, pp. 7–12.
6. Guerra, Chapuis, Duc, Mozharovskyi, Nguyen. Self-Supervised Learning of Graph Representations for Network Intrusion Detection. NeurIPS 2025 (arXiv:2509.16625).
7. Mehavilla, Rodríguez, García, Alesanco. Evaluating large language models effectiveness for flow-based intrusion detection: a comparative study with ML and DL baselines. Artificial Intelligence Review 59(2), art. 50, 2026, doi:10.1007/s10462-025-11432-2.
8. Moustafa. A new distributed architecture for evaluating AI-based security systems at the edge: Network TON_IoT datasets. Sustainable Cities and Society 72:102994, 2021, doi:10.1016/j.scs.2021.102994.
