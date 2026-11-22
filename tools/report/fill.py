"""Fill the report and handoff templates with numbers computed from `outputs/` (none is typed by hand).

Usage: uv run --locked python tools/report/fill.py --tests <passed count from `just test`> [--out DIR]

Writes DIR/docs/intermediate_report.md and DIR/docs/handoff.md (DIR defaults to the repository) from the templates
next to this script, and prints every value as JSON. It refuses to overwrite a report whose TEAM TO WRITE blocks
have been edited; after a re-run of `just evaluate`, fill a copy with `--out` and carry the changed numbers over.
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter
from pathlib import Path

# The JSON has ≥, τ, Δ; a piped stdout on Windows defaults to cp1252.
sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
ap =argparse.ArgumentParser(description="Fill the report and handoff templates from outputs/.")
ap.add_argument("--tests", required=True, help="number of passed tests printed by `just test`")
ap.add_argument("--out", type=Path, help="write docs/ under this directory instead of the repository")
args = ap.parse_args()
here = Path(__file__).resolve().parent
repo = here.parents[1]
n_tests = args.tests
o = repo / "outputs"
m = json.loads((o / "eval/metrics.json").read_text(encoding="utf-8"))
sysd = {s["system"]: s for s in m["systems"]}
TRI = next(k for k in sysd if k.startswith("TriLens"))
HGB = next(k for k in sysd if k.startswith("HGB on window"))
MAXP = next(k for k in sysd if "max-probability" in k)
SHORT = {  # report labels; † marks shortcut controls
    "TriLens": "**TriLens**", "Conn Transformer only": "Conn model only",
    "HGB on window": "HGB baseline", "HGB + max-probability": "HGB max-prob.",
    "Event-count rule": "Event-count rule †", "Identifier-only HGB": "Identifier-only HGB †",
    "View-presence-only HGB": "View-presence HGB †", "Shuffled-label HGB": "Shuffled-label HGB †",
}


def label(name):
    """Short report label for a system name."""
    hits = [v for k, v in SHORT.items() if name.startswith(k)]
    assert len(hits) == 1, name
    return hits[0]


def fmt(iv, pct=False, d=3):
    """Value with its 95% interval."""
    k, d = (100, 1) if pct else (1, d)
    return f"{iv['value'] * k:.{d}f} [{iv['ci_low'] * k:.{d}f}, {iv['ci_high'] * k:.{d}f}]"


def short(iv, pct=False, d=3):
    """Value only."""
    return f"{iv['value'] * 100:.1f}%" if pct else f"{iv['value']:.{d}f}"


def rows(path):
    """CSV rows as dicts."""
    with open(path, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def sep(*widths):
    """Pipe-table separator row; the PDF render sizes columns in proportion to these dash counts."""
    return "|" + "|".join("-" * n for n in widths) + "|"


v = {}
manifest = json.loads((repo / "checkpoints/release/manifest.json").read_text(encoding="utf-8"))
v["EVAL_SHA"] = m["git_sha"][:7]
v["CFG_HASH"] = m["config_hash"]
v["TRAIN_SHA"] = manifest["conn"]["git_sha"][:7]
assert "dirty" not in m["git_sha"] and manifest["text"]["git_sha"] == manifest["conn"]["git_sha"]

# --- data
q = json.loads((o / "data/quality.json").read_text(encoding="utf-8"))
v["ROWS"] = f"{q['cleaning']['rows_in'] / 1e6:.2f}M"
v["REJECTS"] = f"{sum(q['rejects'].values()):,}"
v["DUP_EVAL"] = f"{q['eval_windows_identical_to_train']:,}"
ss = {r["group"]: r for r in rows(o / "data/split_sizes.csv")}
known = [g for g in ss if g.startswith("attack:") and int(ss[g]["train"]) > 0]
split_lines = ["| Windows | normal | known attacks (5 families) | unknown families | benign http |",
               sep(14, 10, 28, 31, 17)]
for sp in ("train", "val", "report_test"):
    unk = [f"{int(ss[g][sp]):,} {g.split(':')[1]}" for g in ss
           if g.startswith("attack:") and g not in known and int(ss[g][sp]) > 0]
    http = int(ss["normal:http"][sp])
    split_lines.append(f"| {sp} | {int(ss['normal'][sp]):,} | {sum(int(ss[g][sp]) for g in known):,} | "
                       f"{' + '.join(unk) or '–'} | {f'{http:,}' if http else '–'} |")
v["SPLIT_TABLE"] = "\n".join(split_lines)
led = json.loads((o / "ledger.json").read_text(encoding="utf-8"))
c = led["counts"]
assert led["total"] <= led["cap"] and led["total"] <= sum(c.values())
hneg = c.get("hard_neg_strings", 0)
hneg_txt = f" + {hneg:,} hard-negative strings" if hneg else ""
v["LEDGER"] = (f"{c['windows']:,} training windows + {c['strings']:,} training strings{hneg_txt} = **{led['total']:,} / "
               f"{led['cap']:,}**, leaving {led['cap'] - led['total']:,} for final-stage labels and feedback")
v["N_MALFORMED"] = str(len(json.loads((repo / "samples/malformed/expected.json").read_text(encoding="utf-8"))))
ct = [r for r in rows(o / "data/count_table.csv") if r["category"] == "attack"]
few = sorted((r["family"], int(r["hosts"])) for r in ct if int(r["hosts"]) <= 3)
v["FEW_HOSTS"] = (", ".join(f for f, _ in few[:-1]) + f" and {few[-1][0]} each come from "
                  f"{few[0][1]} attacker hosts") if len({h for _, h in few}) == 1 else \
    "; ".join(f"{f} comes from {h} attacker hosts" for f, h in few)

# --- parameters
pt = rows(o / "params/parameter_table.csv")
mil = lambda n: f"{int(n) / 1e6:.2f}M"  # noqa: E731
conn = next(r for r in pt if r["component"].startswith(("ConnTransformer", "Conn-sequence")))
lora = next(r for r in pt if r["component"].startswith("ModernBERT"))
other_scratch = [r for r in pt if r["kind"] == "scratch" and r is not conn]
v["P_CONN"] = mil(conn["params"])
v["P_LORA"] = mil(lora["params"])
v["P_LORA_T"] = mil(lora["trainable"])
v["P_STUBS"] = " / ".join(mil(r["params"]) for r in other_scratch) or "0.00M"
v["P_SCRATCH"] = mil(sum(int(r["params"]) for r in pt if r["kind"] == "scratch"))
v["P_PRE"] = mil(sum(int(r["params"]) for r in pt if r["kind"] != "scratch"))
v["P_PLANNED"] = " / ".join(mil(r["params"]) for r in pt if r["count_source"] == "published") or "none (100% instantiated)"
v["P_MAX"] = mil(max(int(r["params"]) for r in pt))
check = json.loads((o / "params/parameter_check.json").read_text(encoding="utf-8"))
assert check["violations"] == [], check["violations"]
v["N_TESTS"] = n_tests

# --- training
ce = rows(o / "training/conn_epochs.csv")
best = max(ce, key=lambda r: float(r["val_macro_f1"]))
v["CONN_F1_E1"] = f"{float(ce[0]['val_macro_f1']):.3f}"
v["CONN_F1_BEST"] = f"{float(best['val_macro_f1']):.4f}"
v["CONN_BEST_E"] = best["epoch"]
v["CONN_LAST_E"] = ce[-1]["epoch"]
te = rows(o / "training/text_epochs.csv")
v["TEXT_AUROC"] = f"{max(float(r['val_auroc']) for r in te):.3f}"

# --- targets (status computed, not typed); the window-level ones become two rows of the results table
T, H = sysd[TRI], sysd[HGB]
p = m["paired"]
cal = m["calibration"]
after = next(k for k in cal if k.startswith("after"))
before = next(k for k in cal if k.startswith("before"))
lat = m["latency"]
X = H["unknown_to_normal_leakage"]["value"]
st = lambda ok: "met" if ok else "**at risk**"  # noqa: E731
tg = [("Known macro-F1 within 1 point of LightGBM",
       f"{short(T['known_macro_f1'])} vs {short(H['known_macro_f1'])}",
       st(p["known_macro_f1_trilens_minus_hgb"]["value"] >= -0.01)),
      ("Leakage ≤ X/2 (X = HGB, same procedure)",
       f"{short(T['unknown_to_normal_leakage'], True)} vs X/2 = {X * 50:.1f}%",
       st(T["unknown_to_normal_leakage"]["value"] <= X / 2)),
      ("OOD AUROC ≥ 0.90 on held-out families", fmt(T["ood_auroc_heldout"]),
       st(T["ood_auroc_heldout"]["value"] >= 0.90)),
      ("ECE after temperature scaling ≤ 0.05",
       f"{cal[after]['ece_equal_width']:.3f} (before: {cal[before]['ece_equal_width']:.3f})",
       st(cal[after]["ece_equal_width"] <= 0.05)),
      ("Cost below LightGBM's", f"{T['cost_per_1000']['value']:,.0f} vs {H['cost_per_1000']['value']:,.0f}",
       st(T["cost_per_1000"]["value"] < H["cost_per_1000"]["value"])),
      ("p95 ≤ 2 s and ≤ 8 GB on ARM64",
       f"{lat['window_total_ms']['p95']:.0f} ms, {lat['peak_rss_mb'] * 2**20 / 1e9:.1f} GB on x86, timed in isolation",
       "on track" if lat["window_total_ms"]["p95"] <= 2000 and lat["peak_rss_mb"] * 2**20 <= 8e9 else "**at risk**"),
      ("Analyst triage time halved (5 volunteers)", "final-stage study", "on track")]
esc_ok = st(T["benign_false_escalation"]["value"] <= 0.02)

# --- results table: CIs on the classification and escalation columns (all CIs: outputs/eval/results_table.md)
lines = ["| System | Known macro-F1 | Leakage % (primary) | False esc. % | OOD AUROC | Cost/1,000 |",
         sep(11, 13, 14, 9, 10, 8),  # measured: the widest cells just fit unwrapped
         f"| *Target* | *≥ {H['known_macro_f1']['value'] - 0.01:.3f}* | *≤ {X * 50:.1f}* | "
         f"*≤ 2.0* | *≥ 0.90* | *< {H['cost_per_1000']['value']:,.0f}* |"]
ctrl = [s for s in m["systems"] if label(s["system"]).endswith("†")]
for s in m["systems"]:
    if s["system"] not in (TRI, HGB, MAXP):  # the rest are in outputs/eval/results_table.md
        continue
    ood = f"{s['ood_auroc_heldout']['value']:.3f}" if s.get("ood_auroc_heldout") else "n/a"
    lines.append(f"| {label(s['system'])} | {fmt(s['known_macro_f1'])} | {fmt(s['unknown_to_normal_leakage'], True)} | "
                 f"{fmt(s['benign_false_escalation'], True)} | {ood} | {s['cost_per_1000']['value']:,.0f} |")
    if s["system"] == TRI:
        lines.append(f"| *Status* | {tg[0][2]} | {tg[1][2]} | {esc_ok} | {tg[2][2]} | {tg[4][2]} |")
L, e1k = sysd[MAXP], T["escalations_per_1000"]
v["RESULTS_TABLE"] = "\n".join(lines) + (
    f"\n\n*{m['windows']:,} report_test windows; HGB = HistGradientBoosting on window aggregates. Proposal targets: "
    "HGB macro-F1 − 0.01; X/2, X = HGB leakage, same procedure (D-PRIMARY; proposal's literal X: HGB max-prob.; "
    f"X/2 = {L['unknown_to_normal_leakage']['value'] * 50:.1f}%). "
    f"TriLens OOD AUROC {fmt(T['ood_auroc_heldout'])}; held-out benign http "
    f"escalated {fmt(T['heldout_service_false_escalation'], True)}%; {e1k['value']:.0f} [{e1k['ci_low']:.0f}, "
    f"{e1k['ci_high']:.0f}] escalations per 1,000; all systems, CIs: `outputs/eval/results_table.md`. "
    f"{len(ctrl)} shortcut controls: macro-F1 ≤ {max(s['known_macro_f1']['value'] for s in ctrl):.3f}, leakage ≥ "
    f"{min(s['unknown_to_normal_leakage']['value'] for s in ctrl):.0%}.*")
str_sys = m["strings"]["systems"]
lora_k = next(k for k in str_sys if k.startswith("ModernBERT"))
others = [k for k in str_sys if k != lora_k]
v["STRINGS_LINE"] = (f"**String model** ({m['strings']['items']:,} value-disjoint test strings, held-out DGA families): "
                     f"AUROC {fmt(str_sys[lora_k]['auroc'])} vs "
                     + ", ".join(f"{k} {short(str_sys[k]['auroc'])}" for k in others) + ".")
v["TARGETS_LINE"] = (f"**Other targets:** ECE ≤ 0.05 {tg[3][2]}; Tier 1 ≤ 50 ms not measurable yet (stub); "
                     f"p95 ≤ 2 s, ≤ 8 GB on ARM64 {tg[5][2]} ({tg[5][1]}); triage time: final stage.")
v["LAT_P95"] = f"{lat['window_total_ms']['p95']:.0f}"

# --- baseline evidence
v["PD_F1"] = fmt(p["known_macro_f1_trilens_minus_hgb"])
v["PD_LEAK"] = fmt(p["leakage_trilens_minus_hgb"], True) + " points"
v["PD_ESC"] = fmt(p["benign_escalation_trilens_minus_hgb"], True) + " points"
pc = p["cost_per_1000_trilens_minus_hgb"]
v["PD_COST"] = f"{pc['value']:+.0f} [{pc['ci_low']:+.0f}, {pc['ci_high']:+.0f}]"
pf = {r["group"]: r for r in rows(o / "eval/per_family_trilens.csv")}
cf = {r["true"]: r for r in rows(o / "eval/confusion_conn_argmax.csv")}


def fam(name):
    """Verdict counts and conn-model argmax for one held-out family."""
    r, c = pf[f"attack:{name}"], cf[f"attack:{name}"]
    top = sorted(((int(n), k) for k, n in c.items() if k != "true" and int(n) > 0), reverse=True)
    return (f"{r['normal']}/{r['windows']} called normal, {r['malicious']} malicious, {r['anomalous']} anomalous "
            f"(conn argmax: {', '.join(f'{n} {k}' for n, k in top)})")


v["RANSOM"] = fam("ransomware")
v["RANSOM_N"] = f"{pf['attack:ransomware']['normal']} of {pf['attack:ransomware']['windows']}"
v["BACKDOOR"] = fam("backdoor")
v["X_SAME"] = short(H["unknown_to_normal_leakage"], True)
v["X_LITERAL"] = short(sysd[MAXP]["unknown_to_normal_leakage"], True)
thr = json.loads((repo / "configs/thresholds.json").read_text(encoding="utf-8"))
v["VAL_LEAK"] = f"{thr['validation']['unknown_to_normal_leakage']:.1%}"

# --- calibration
v["ECE_TABLE"] = (f"{cal[before]['ece_equal_width']:.3f} before temperature, {cal[after]['ece_equal_width']:.3f} after "
                  f"(T = {m['thresholds']['temperature']:.3f})")
bins = [r for r in rows(o / "eval/calibration_bins_after.csv") if r["scheme"] == "width"]
top = bins[-1]
v["ECE_SUMMARY"] = f"{int(top['count']) / sum(int(r['count']) for r in bins):.0%} ({int(top['count']):,})"
v["THETA"] = f"{m['thresholds']['theta']:.3f}"

# --- demo test cases
summ = json.loads((o / "demo/summary.json").read_text(encoding="utf-8"))
assert "dirty" not in summ["git_sha"]  # [:7] would hide the suffix
v["DEMO_SHA"] = summ["git_sha"][:7]
recs = [json.loads(line) for line in (o / "demo/verdicts.jsonl").read_text(encoding="utf-8").splitlines()]
for w, r in zip((w for i in summ["inputs"] for w in i["windows"]), recs, strict=True):  # same order, one per verdict
    w["rec"] = r
inp = {i["input"].split("/")[-1]: i for i in summ["inputs"]}


def pick(name, pred):
    """First demo window of one input that matches pred."""
    return next(w for w in inp[name]["windows"] if pred(w))


def expected(w):
    """Verdict the true group calls for: normal, the trained family's name, else anomalous (unseen family)."""
    g = w["true_group"]
    return "cannot_assess" if g is None else "normal" if g.startswith("normal") else \
        f"malicious {g.removeprefix('attack:')}" if g in known else "anomalous"


def actual(w):
    """Verdict plus the family it names."""
    return f"{w['verdict']} {w['family']}" if w["family"] else w["verdict"]


nm = sorted((w for w in inp["val_mix"]["windows"] if w["true_group"] == "normal" and w["verdict"] == "normal"),
            key=lambda w: w["rec"]["evidence"]["n_events"])
cases = [
    ("val_mix", nm[len(nm) // 2]),  # median events: a representative normal
    ("val_mix", pick("val_mix", lambda w: w["verdict"] == "malicious" and w["true_group"] == f"attack:{w['family']}")),
    ("val_abstain", pick("val_abstain", lambda w: "low_confidence" in w["reasons"])),
    ("ragged_record", inp["ragged_record"]["windows"][0]),
]
disc = [(n, w) for n in ("val_mix", "val_abstain") for w in inp[n]["windows"]
        if w["true_group"] and w["true_group"].startswith("normal") and w["verdict"] != "normal"]
tc = ["| Input, true group | Events | Expected | Actual verdict (reasons, confidence) | ID |",
      sep(10, 6, 7, 17, 5)]
for name, w in cases + disc[:1]:
    conf = f", {w['confidence']:.4f}" if w.get("confidence") is not None else ""
    r = w["rec"]
    where = f"{name}, {w['true_group'].removeprefix('attack:')}" if w["window_id"] else name
    n_ev = f"{r['evidence']['n_events']:,}{' + strings' if r['views']['strings'] else ''}" if r["evidence"] else "–"
    tc.append(f"| {where} | {n_ev} | {expected(w)} | **{w['verdict']}**{' ' + w['family'] if w['family'] else ''} "
              f"({', '.join(w['reasons'])}{conf}) | {r['verdict_id'][:8]} |")
v["TEST_CASES"] = "\n".join(tc)
mix = inp["val_mix"]["windows"]
off = {}  # actual verdict (reasons) -> true groups of the val_mix windows that got it instead of the expected one
for w in mix:
    if actual(w) != expected(w):
        k = f"{actual(w)} ({', '.join(w['reasons'])})"
        off.setdefault(k, Counter())[w["true_group"].removeprefix("attack:")] += 1
v["DEMO_MATCH"] = f"{sum(actual(w) == expected(w) for w in mix)} of {len(mix)} *val_mix* windows match exactly" + (
    "; others: " + "; ".join(", ".join(f"{g}{f' ×{n}' if n > 1 else ''}" for g, n in c.items()) + f" → {k}"
                             for k, c in off.items()) if off else "") + "."
if disc:
    n, w = disc[0]
    ev = w["rec"]["evidence"]
    ts = ev.get("top_strings") or []
    s0 = ts[0] if ts else {}
    v["DISCREPANCY"] = (f"a {w['true_group']} validation window in `{n}` is escalated ({', '.join(w['reasons'])}): "
                        f"conn P(normal) {ev['class_probs']['normal']:.3f}, string score {ev['string_score']:.4f} "
                        f"≥ τ_s = {m['thresholds']['tau_s']:.4f}; top string {json.dumps(s0)}")
else:
    v["DISCREPANCY"] = "no demo window disagrees with its true group"
reasons = rows(o / "eval/reasons_trilens.csv")
esc = sum(int(r["len"]) for r in reasons if r["group"].startswith("normal") and r["reason"] == "views_disagree")
benign = int(pf["normal"]["windows"]) + int(pf["normal:http"]["windows"])
v["STR_ESC"] = f"{esc} of {benign:,} ({esc / benign:.1%})"

# --- fresh-clone run (outputs/fresh_clone/: run.log and the container's metrics.json, from tools/fresh_clone.sh)
fc = o / "fresh_clone"
if (fc / "run.log").exists():
    log = (fc / "run.log").read_text(encoding="utf-8")
    steps = re.findall(r"^===== (.+?)  \[(\d\d):(\d\d):(\d\d)\]$", log, flags=re.M)
    secs = [int(h) * 3600 + int(mi) * 60 + int(s) for _, h, mi, s in steps]
    host = re.search(r"^Linux \S+ \S+ .* (\S+) GNU/Linux$", log, flags=re.M)
    commit = re.search(r"^([0-9a-f]{7,40}) ", log, flags=re.M)
    tests = re.findall(r"^\d+ passed.*$", log, flags=re.M)
    fc_passed = int(tests[-1].split()[0]) if tests else int(n_tests)
    lines = [f"Clean `debian:trixie-slim` container ({host.group(1) if host else 'unknown arch'}), only git, curl and CA "
             f"certificates added, commit `{commit.group(1) if commit else '?'}`; full log in `outputs/fresh_clone/run.log`. "
             f"`just test`: {tests[-1] if tests else 'no pytest summary found'}"
             + (f" (the release passes {n_tests}: tests were added after that commit)"
                if int(n_tests) > fc_passed else "") + ".", "",
             "| Step | Minutes |", "|---|---|"]
    lines += [f"| {name} | {(b - a) % 86400 / 60:.1f} |" for (name, *_), a, b in zip(steps, secs, secs[1:], strict=False)]
    if (fc / "metrics.json").exists():
        cm = json.loads((fc / "metrics.json").read_text(encoding="utf-8"))
        diffs, other = [], []

        def walk(x, y, path=""):
            """Collect numeric differences and other changed leaves between two metrics files."""
            if isinstance(x, dict):
                for k in sorted(set(x) | set(y)):
                    walk(x.get(k), y.get(k), f"{path}/{k}")
            elif isinstance(x, list):
                for i, (a, b) in enumerate(zip(x, y, strict=True)):
                    walk(a, b, f"{path}[{i}]")
            elif isinstance(x, float) and isinstance(y, float):
                diffs.append(abs(x - y))
            elif x != y:
                other.append(path)

        walk({k: x for k, x in m.items() if k not in ("latency", "seconds", "utc")},
             {k: x for k, x in cm.items() if k not in ("latency", "seconds", "utc")})
        clat = cm["latency"]
        lines += ["", f"**Linux vs the committed Windows run** (`outputs/fresh_clone/metrics.json`, same checkpoints; this "
                  f"container run is one more `report_test` read, logged only inside the container): largest difference "
                  f"in any metric {max(diffs):.1e} (BLAS rounding); other "
                  f"changed fields: {', '.join(f'`{x}`' for x in other) or 'none'} (Python {cm['python']} here: uv "
                  f"installs the newest 3.14 patch; the config hash then differed by OS, fixed in f93825d). Container "
                  f"latency p95 {clat['window_total_ms']['p95']:.0f} ms per window, peak RSS "
                  f"{clat['peak_rss_mb'] * 2**20 / 1e9:.1f} GB (this process also built the processed data on first use)."]
    lines += ["", "Re-run (Docker; from the repository root): `docker run --rm -v \"$PWD:/src:ro\" debian:trixie-slim "
              "sh /src/tools/fresh_clone.sh HEAD full`."]
    v["RUN_LOG"] = "\n".join(lines)
else:
    v["RUN_LOG"] = "Not run yet: there is no `outputs/fresh_clone/run.log` (written by `tools/fresh_clone.sh`)."

reads = (o / "test_access.jsonl").read_text(encoding="utf-8").splitlines()
v["TEST_READS"] = str(sum(json.loads(r)["split"] == "report_test" for r in reads if r.strip()))

# --- handoff headline (same sources)
S = m["strings"]["systems"]
lora_k = next(k for k in S if k.startswith("ModernBERT"))
ngram_k = next(k for k in S if k.startswith("char"))
pct = lambda iv: f"{iv['value'] * 100:.1f}% [{iv['ci_low'] * 100:.1f}, {iv['ci_high'] * 100:.1f}]"  # noqa: E731
hd = ["All numbers are copied by script from `outputs/` (none typed by hand).", "",
      "| | TriLens | HGB baseline (same procedure) | Target | Status |", "|---|---|---|---|---|",
      f"| Unknown → normal leakage (primary) | {pct(T['unknown_to_normal_leakage'])} | "
      f"{pct(H['unknown_to_normal_leakage'])} = X | ≤ X/2 = {X * 50:.1f}% | {tg[1][2]} |",
      f"| Known macro-F1 | {fmt(T['known_macro_f1'])} | {fmt(H['known_macro_f1'])} | within 1 point | {tg[0][2]}: "
      f"paired Δ {v['PD_F1']} |",
      f"| Benign false escalation | {pct(T['benign_false_escalation'])} | {short(H['benign_false_escalation'], True)} "
      f"| ≤ 2% | {st(T['benign_false_escalation']['value'] <= 0.02)} (the string view adds {v['STR_ESC']} benign "
      "windows) |",
      f"| OOD AUROC, held-out families | {fmt(T['ood_auroc_heldout'])} | {fmt(H['ood_auroc_heldout'])} | ≥ 0.90 | "
      f"{tg[2][2]} |",
      f"| ECE (equal-width, 15 bins) | {cal[before]['ece_equal_width']:.3f} before T, "
      f"{cal[after]['ece_equal_width']:.3f} after | – | ≤ 0.05 | {tg[3][2]} |",
      f"| Cost / 1,000 windows | {T['cost_per_1000']['value']:,.0f} | {H['cost_per_1000']['value']:,.0f} | "
      f"lower than baseline | {tg[4][2]}: paired Δ {v['PD_COST']} |",
      f"| String model AUROC ({m['strings']['items']:,} strings) | LoRA {fmt(S[lora_k]['auroc'])} | char n-gram LR "
      f"{S[ngram_k]['auroc']['value']:.3f} | – | {'LoRA ahead' if S[lora_k]['auroc']['value'] > S[ngram_k]['auroc']['value'] else 'LoRA behind'} |"]
v["HEADLINE"] = "\n".join(hd)

sys.stdout.write(json.dumps(v, indent=1, ensure_ascii=False) + "\n")
out = args.out or repo
marker = "TEAM TO WRITE"
for src, doc in (("intermediate_report.template.md", "docs/intermediate_report.md"),
                 ("handoff.template.md", "docs/handoff.md")):
    t = (here / src).read_text(encoding="utf-8")
    target = out / doc
    if "report" in src and target.exists() and target.read_text(encoding="utf-8").count(marker) < t.count(marker):
        sys.exit(f"{target} has edited TEAM TO WRITE blocks; not overwriting (use --out to fill a copy)")
    for k, val in v.items():
        t = t.replace(f"__{k}__", val)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(t.encode("utf-8"))
    sys.stdout.write(f"{target} placeholders left: {sorted(set(re.findall(r'__[A-Z0-9_]+__', t)))}\n")
