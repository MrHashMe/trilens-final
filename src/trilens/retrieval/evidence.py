"""Frozen all-MiniLM-L6-v2 evidence retrieval, ATT&CK v19.2 index builder, summaries and counterfactual hints.

All inference is strictly offline (``local_files_only=True``) using ``transformers`` + ``torch`` mean-pooling
with zero ``sentence-transformers`` dependency and zero runtime LLM calls.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from transformers import AutoModel, AutoTokenizer

from trilens.pipeline.verdict import RetrievedEvidence
from trilens.utils.config import Config, StrictModel

_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_CITATION = re.compile(r"\(Citation:[^)]+\)")
_HTML_TAG = re.compile(r"<[^>]+>")
_WHITESPACE = re.compile(r"\s+")

# Domain-rich phrasing per known family to bridge Zeek host-window telemetry to MITRE ATT&CK v19.2 descriptions.
_FAMILY_QUERY_HINTS: dict[str, str] = {
    "scanning": "active network port scanning vulnerability scanning host discovery probing open services",
    "dos": "network denial of service endpoint resource exhaustion high rate request flood",
    "ddos": "distributed network denial of service flood high volume connection saturation",
    "password": "credential access brute force password guessing spraying authentication login attempts",
    "xss": "exploit public facing web application cross site scripting malicious HTTP URI script injection",
    "injection": "exploit public facing web application SQL injection command injection malicious HTTP parameters",
    "backdoor": "command and control persistent remote access reverse shell encrypted application layer protocol",
    "ransomware": "data encrypted for impact ransomware SMB file share lateral encryption burst",
}


def _clean_stix_text(text: str) -> str:
    """Strip STIX markdown links, citations, HTML tags and excess whitespace."""
    s = _MD_LINK.sub(r"\1", text)
    s = _CITATION.sub("", s)
    s = _HTML_TAG.sub(" ", s)
    return _WHITESPACE.sub(" ", s).strip()


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


class MiniLMEncoder:
    """Frozen all-MiniLM-L6-v2 encoder via transformers + torch attention-masked mean-pooling and L2 norm."""

    def __init__(self, model_dir: Path, max_length: int = 128) -> None:
        """Load local weights strictly offline and freeze every parameter."""
        self.model_dir = Path(model_dir)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    def parameter_count(self) -> int:
        """Exact count of instantiated model parameters."""
        return sum(p.numel() for p in self.model.parameters())

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Encode texts into L2-normalized float32 embeddings of shape ``(N, 384)``."""
        if not texts:
            hidden = int(self.model.config.hidden_size)
            return np.zeros((0, hidden), dtype=np.float32)
        out: list[np.ndarray] = []
        with torch.no_grad():
            for off in range(0, len(texts), batch_size):
                batch = texts[off : off + batch_size]
                tok = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                hidden_states = self.model(**tok).last_hidden_state
                mask = tok["attention_mask"].unsqueeze(-1).type_as(hidden_states)
                pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
                normed = F.normalize(pooled, p=2, dim=-1)
                out.append(normed.cpu().numpy().astype(np.float32))
        return np.concatenate(out, axis=0)


def extract_attack_techniques(stix_path: Path, out_path: Path) -> list[dict[str, Any]]:
    """Extract active MITRE ATT&CK Enterprise v19.2 techniques from the pinned STIX bundle into compact JSON."""
    raw_bytes = stix_path.read_bytes()
    source_sha = hashlib.sha256(raw_bytes).hexdigest()
    bundle = json.loads(raw_bytes.decode("utf-8"))
    objs = bundle.get("objects", [])

    tactic_map: dict[str, str] = {}
    for obj in objs:
        if obj.get("type") != "x-mitre-tactic" or obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        short = obj.get("x_mitre_shortname")
        ext_id = next(
            (
                r["external_id"]
                for r in obj.get("external_references", [])
                if r.get("source_name") == "mitre-attack"
            ),
            None,
        )
        if short and ext_id:
            tactic_map[str(short)] = f"{ext_id} {obj.get('name', short)}"

    techniques: list[dict[str, Any]] = []
    for obj in objs:
        if obj.get("type") != "attack-pattern" or obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        ref_id = next(
            (
                r["external_id"]
                for r in obj.get("external_references", [])
                if r.get("source_name") == "mitre-attack"
            ),
            None,
        )
        if not ref_id:
            continue
        title = str(obj.get("name", "")).strip()
        desc = _clean_stix_text(str(obj.get("description", "")))
        tactics = [
            tactic_map[p["phase_name"]]
            for p in obj.get("kill_chain_phases", [])
            if p.get("kill_chain_name") == "mitre-attack" and p.get("phase_name") in tactic_map
        ]
        primary_tactic = tactics[0] if tactics else "Enterprise ATT&CK"
        snippet = _truncate(desc, 290)
        first_part = _truncate(desc, 480)
        embed_text = f"{ref_id} {title}. Tactics: {', '.join(tactics) or primary_tactic}. {first_part}"
        techniques.append(
            {
                "ref_id": str(ref_id),
                "title": title,
                "tactic": primary_tactic,
                "tactics": tactics or [primary_tactic],
                "snippet": snippet,
                "embed_text": embed_text,
            }
        )

    techniques.sort(key=lambda r: r["ref_id"])
    payload = {
        "attack_version": "19.2",
        "source_file": stix_path.name,
        "source_sha256": source_sha,
        "count": len(techniques),
        "techniques": techniques,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    logger.bind(count=len(techniques), out=str(out_path)).info("extracted MITRE ATT&CK v19.2 techniques")
    return techniques


def build_attack_index(
    model_dir: Path,
    techniques_file: Path,
    index_file: Path,
    stix_fallback: Path | None = None,
    max_length: int = 128,
) -> Path:
    """Build and persist the frozen MiniLM cosine index ``checkpoints/release/attack_index.npz``."""
    if not techniques_file.exists():
        if stix_fallback is not None and stix_fallback.exists():
            extract_attack_techniques(stix_fallback, techniques_file)
        else:
            raise FileNotFoundError(f"missing {techniques_file} and no STIX bundle at {stix_fallback}")
    raw_bytes = techniques_file.read_bytes()
    tech_sha = hashlib.sha256(raw_bytes).hexdigest()
    doc = json.loads(raw_bytes.decode("utf-8"))
    techs: list[dict[str, Any]] = doc["techniques"]

    encoder = MiniLMEncoder(model_dir, max_length=max_length)
    embeddings = encoder.encode([str(t["embed_text"]) for t in techs])

    index_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        index_file,
        embeddings=embeddings.astype(np.float32),
        ref_ids=np.array([str(t["ref_id"]) for t in techs], dtype=np.str_),
        titles=np.array([str(t["title"]) for t in techs], dtype=np.str_),
        tactics=np.array([str(t["tactic"]) for t in techs], dtype=np.str_),
        all_tactics=np.array([json.dumps(t["tactics"]) for t in techs], dtype=np.str_),
        snippets=np.array([str(t["snippet"]) for t in techs], dtype=np.str_),
        techniques_sha256=np.array(tech_sha, dtype=np.str_),
    )
    logger.bind(count=len(techs), dim=int(embeddings.shape[1]), out=str(index_file)).info(
        "built ATT&CK MiniLM index"
    )
    return index_file


def build_index_from_config(cfg: Config) -> Path:
    """CLI/Justfile helper to build ``cfg.retrieval.index_file`` from config paths."""
    stix = cfg.paths.raw_attack / "enterprise-attack-19.2.json"
    return build_attack_index(
        model_dir=cfg.retrieval.model_dir,
        techniques_file=cfg.retrieval.techniques_file,
        index_file=cfg.retrieval.index_file,
        stix_fallback=stix if stix.exists() else None,
        max_length=cfg.retrieval.max_length,
    )


def build_telemetry_query(
    *,
    verdict: str,
    reasons: list[str],
    family: str | None = None,
    tactic: str | None = None,
    dominant_service: str | None = None,
    top_resp_p: int | None = None,
    n_events: int = 0,
    distinct_peers: int = 0,
    top_strings: list[str] | None = None,
    dissenting_view: str | None = None,
    periodicity_peak: float = 0.0,
    rule_ids: list[str] | None = None,
    ood_knn_distance: float = 0.0,
) -> str:
    """Translate structured host-window telemetry into a concise semantic retrieval query."""
    parts: list[str] = []
    if family and family in _FAMILY_QUERY_HINTS:
        parts.append(_FAMILY_QUERY_HINTS[family])
    elif family:
        parts.append(f"network attack {family}")
    if tactic:
        parts.append(f"tactic {tactic}")

    strings = top_strings or []
    joined = " ".join(strings).lower()
    if any(s.startswith("[dns] ") for s in strings) and (
        dissenting_view == "strings" or "views_disagree" in reasons
    ):
        parts.append("domain generation algorithm DGA dynamic resolution DNS command and control server name")
    if periodicity_peak >= 0.35:
        parts.append(
            "periodic beaconing command and control automated regular interval callback TLS encrypted channel"
        )
    if any(tok in joined for tok in ("sqlmap", "union select", "or '1'='1", "waitfor", "1=1")):
        parts.append("SQL injection exploit public facing web application database query manipulation")
    if any(tok in joined for tok in ("<script", "onerror=", "onload=", "javascript:", "xsstrike")):
        parts.append("cross site scripting exploit public facing web application malicious URI script")
    if any(tok in joined for tok in ("../", "..%2f", "/etc/passwd", ".env", "win.ini")):
        parts.append("directory traversal exploit public facing web application file inclusion")
    if any(tok in joined for tok in ("nmap", "masscan", "nikto", "gobuster", "dirbuster")):
        parts.append("active scanning vulnerability scanning network service discovery port scan")
    if any(tok in joined for tok in ("hydra", "medusa", "patator")):
        parts.append("brute force credential access password guessing login attempts")
    if any(s.startswith("[weird] ") for s in strings):
        parts.append("protocol anomaly weird network packet manipulation evasion")

    if dominant_service and dominant_service not in ("-", "none"):
        svc = dominant_service.lower()
        if svc in ("ssh", "ftp", "rdp"):
            parts.append(f"remote service {svc} credential access brute force or lateral movement")
        elif svc in ("smb", "dce_rpc"):
            parts.append(f"SMB Windows admin share {svc} lateral movement or ransomware file encryption")
        elif svc == "dns":
            parts.append("DNS application layer protocol tunneling or dynamic resolution")
        elif svc in ("http", "ssl"):
            parts.append(f"web {svc} application layer protocol traffic")
    if top_resp_p in (22, 23, 3389, 21) and not family:
        parts.append("remote services authentication brute force or lateral movement")
    if top_resp_p in (445, 139, 135) and not family:
        parts.append("SMB remote file share lateral movement encryption")
    if distinct_peers >= 15 and n_events >= 30 and not family:
        parts.append("network service discovery active scanning multiple destination hosts")
    if n_events >= 500 and distinct_peers <= 3 and not family:
        parts.append("network denial of service high volume flood traffic")
    if "ood_knn" in reasons and not parts:
        parts.append(
            f"unfamiliar anomalous network behavior out of distribution traffic (d_knn={ood_knn_distance:.2f})"
        )
    if not parts:
        parts.append(f"Zeek network connection telemetry verdict {verdict} {' '.join(reasons)}")
    return " ".join(parts)[:400]


_CONFIRMED_ATTACK_DISPOSITIONS: frozenset[str] = frozenset(
    {"confirmed_malicious_family", "corrected_attack_family"}
)
_EXCLUDED_FEEDBACK_DISPOSITIONS: frozenset[str] = frozenset(
    {"confirmed_benign", "corrected_benign", "appropriate_referral_unresolved"}
)
_BENIGN_FEEDBACK_LABELS: frozenset[str] = frozenset({"", "benign", "normal"})


def _extract_confirmed_attack_label(rec: dict[str, Any]) -> str | None:
    """Return confirmed attack family label eligible for retrieval indexing, or ``None`` if excluded.

    Aligned with v1.4.2 FeedbackRecord disposition contract:
    - Accepts ``disposition in ("confirmed_malicious_family", "corrected_attack_family")`` using
      ``corrected_label or original_family`` (falling back to ``family``).
    - Accepts legacy records (empty/absent ``disposition``) with ``analyst_action in ("confirm", "relabel")``
      AND an explicit non-benign ``corrected_label``.
    - Strictly excludes ``confirmed_benign``, ``corrected_benign``, ``appropriate_referral_unresolved``,
      ``reject``, and legacy ambiguous unlabeled ``confirm`` rows.
    """
    disposition = str(rec.get("disposition") or "").strip()
    if disposition in _EXCLUDED_FEEDBACK_DISPOSITIONS:
        return None
    if disposition in _CONFIRMED_ATTACK_DISPOSITIONS:
        raw_lbl = rec.get("corrected_label") or rec.get("original_family") or rec.get("family")
        lbl = str(raw_lbl or "").strip()
        return None if lbl.lower() in _BENIGN_FEEDBACK_LABELS else lbl
    if disposition:
        return None
    action = str(rec.get("analyst_action") or rec.get("action") or "").strip()
    if action not in ("confirm", "relabel"):
        return None
    lbl = str(rec.get("corrected_label") or "").strip()
    if lbl.lower() in _BENIGN_FEEDBACK_LABELS:
        return None
    return lbl


class EvidenceRetriever:
    """Offline cosine retriever over ATT&CK v19.2 techniques and optional confirmed analyst incidents."""

    def __init__(
        self,
        model_dir: Path,
        index_file: Path,
        feedback_file: Path | None = None,
        max_length: int = 128,
    ) -> None:
        """Load the frozen MiniLM encoder and prebuilt ATT&CK v19.2 index."""
        self.encoder = MiniLMEncoder(model_dir, max_length=max_length)
        data = np.load(index_file, allow_pickle=False)
        self.embeddings: np.ndarray = data["embeddings"].astype(np.float32)
        self.ref_ids: list[str] = [str(x) for x in data["ref_ids"].tolist()]
        self.titles: list[str] = [str(x) for x in data["titles"].tolist()]
        self.tactics: list[str] = [str(x) for x in data["tactics"].tolist()]
        self.all_tactics: list[list[str]] = [json.loads(str(x)) for x in data["all_tactics"].tolist()]
        self.snippets: list[str] = [str(x) for x in data["snippets"].tolist()]
        self.sources: list[str] = ["attack_v19.2"] * len(self.ref_ids)
        if feedback_file is not None and feedback_file.exists():
            self._append_confirmed_cases(feedback_file)

    def _append_confirmed_cases(self, feedback_file: Path) -> None:
        """Index confirmed/relabelled non-benign attack analyst cases from ``feedback.jsonl``."""
        case_texts: list[str] = []
        meta: list[tuple[str, str, str, str]] = []
        for line in feedback_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            label = _extract_confirmed_attack_label(rec)
            if label is None:
                continue
            vid = str(rec.get("verdict_id", "case"))[:12]
            tactic = str(rec.get("corrected_tactic") or "Analyst Confirmed")
            reason_text = str(rec.get("reason_text") or rec.get("note") or f"Confirmed {label} incident")
            title = f"Confirmed case: {label}"
            snippet = _truncate(reason_text, 290)
            case_texts.append(f"{title} {tactic} {reason_text}")
            meta.append((f"CASE-{vid}", title, tactic, snippet))
        if not case_texts:
            return
        embs = self.encoder.encode(case_texts)
        self.embeddings = np.concatenate([self.embeddings, embs], axis=0)
        for ref_id, title, tactic, snippet in meta:
            self.ref_ids.append(ref_id)
            self.titles.append(title)
            self.tactics.append(tactic)
            self.all_tactics.append([tactic])
            self.snippets.append(snippet)
            self.sources.append("confirmed_case")

    def retrieve(
        self,
        query: str,
        tactic_hint: str | None = None,
        k: int = 3,
    ) -> list[RetrievedEvidence]:
        """Return top-``k`` matching ATT&CK v19.2 techniques (and confirmed cases) by cosine similarity."""
        q_emb = self.encoder.encode([query])[0]
        raw_sims = self.embeddings @ q_emb
        rank_scores = raw_sims.copy()
        if tactic_hint:
            hint_prefix = tactic_hint.split()[0]
            for i, tac_list in enumerate(self.all_tactics):
                if any(t.startswith(hint_prefix) for t in tac_list):
                    rank_scores[i] += 0.08
        top_idx = np.argsort(-rank_scores)[:k]
        results: list[RetrievedEvidence] = []
        for idx in top_idx:
            i = int(idx)
            sim = float(np.clip(raw_sims[i], -1.0, 1.0))
            results.append(
                RetrievedEvidence(
                    source="confirmed_case" if self.sources[i] == "confirmed_case" else "attack_v19.2",
                    ref_id=self.ref_ids[i],
                    title=self.titles[i],
                    tactic=self.tactics[i],
                    similarity=round(sim, 4),
                    snippet=_truncate(self.snippets[i], 300),
                )
            )
        return results

    def retrieve_for_window(self, k: int = 3, **kwargs: Any) -> list[RetrievedEvidence]:
        """Convenience wrapper combining :func:`build_telemetry_query` and :meth:`retrieve`."""
        query = build_telemetry_query(**kwargs)
        tactic_hint = kwargs.get("tactic") if kwargs.get("verdict") == "malicious" else None
        return self.retrieve(query=query, tactic_hint=tactic_hint, k=k)


def render_summary(
    *,
    host: str,
    verdict: str,
    reasons: list[str],
    family: str | None,
    tactic: str | None,
    n_events: int,
    distinct_peers: int,
    p_normal: float,
    ood_knn_distance: float,
    disagreement_score: float,
    dissenting_view: str | None,
    string_score: float | None,
    rule_ids: list[str],
    retrieved: list[RetrievedEvidence],
) -> str:
    """Generate a deterministic, plain-English analyst summary (<= 400 chars, zero LLM calls)."""
    reason = reasons[0] if reasons else "unknown"
    top_ref = f" Top match: {retrieved[0].ref_id} ({retrieved[0].title})." if retrieved else ""
    if verdict == "normal":
        if reason == "tier1_filtered":
            msg = (
                f"Host {host} ({n_events} conns, {distinct_peers} peers) cleared at Tier 1 "
                f"as routine benign traffic with no uncached suspicious strings or beacon periodicity."
            )
        elif reason == "tier0_rule":
            msg = f"Host {host} ({n_events} conns) cleared via site allowlist rule {', '.join(rule_ids)}."
        else:
            msg = (
                f"Host {host} ({n_events} conns, {distinct_peers} peers) scored normal "
                f"(P_normal={p_normal:.2f}, d_knn={ood_knn_distance:.2f}, D={disagreement_score:.2f})."
            )
    elif verdict == "malicious":
        fam_txt = f"{family} ({tactic})" if tactic else (family or "known attack")
        if reason == "tier0_rule":
            msg = (
                f"Host {host} ({n_events} conns, {distinct_peers} peers) matched Tier-0 rule "
                f"{', '.join(rule_ids)} indicating {fam_txt}.{top_ref}"
            )
        else:
            msg = (
                f"Host {host} ({n_events} conns, {distinct_peers} peers) classified malicious as "
                f"{fam_txt} (P_normal={p_normal:.2f}, d_knn={ood_knn_distance:.2f}).{top_ref}"
            )
    else:  # anomalous
        if reason == "views_disagree":
            view_txt = dissenting_view or "cross-view"
            str_txt = f", text={string_score:.2f}" if string_score is not None else ""
            msg = (
                f"Host {host} ({n_events} conns, {distinct_peers} peers) escalated for review: "
                f"{view_txt} view disagreed with traffic (D={disagreement_score:.2f}{str_txt}).{top_ref}"
            )
        elif reason == "ood_knn":
            msg = (
                f"Host {host} ({n_events} conns, {distinct_peers} peers) escalated as unfamiliar "
                f"out-of-distribution traffic (d_knn={ood_knn_distance:.2f}, P_normal={p_normal:.2f}).{top_ref}"
            )
        else:
            msg = (
                f"Host {host} ({n_events} conns, {distinct_peers} peers) escalated due to low "
                f"confidence (P_normal={p_normal:.2f}, d_knn={ood_knn_distance:.2f}).{top_ref}"
            )
    return _truncate(msg, 400)


def render_counterfactual_hint(
    *,
    verdict: str,
    reasons: list[str],
    family: str | None,
    p_normal: float,
    theta: float,
    tau_m: float,
    ood_knn_distance: float,
    lambda_ood: float | None,
    disagreement_score: float,
    dissenting_view: str | None,
    top_strings: list[str],
    rule_ids: list[str],
    periodicity_peak: float = 0.0,
    byte_asymmetry: float | None = None,
    n_events: int = 0,
) -> str:
    """Generate a deterministic single-perturbation counterfactual hint (<= 300 chars)."""
    reason = reasons[0] if reasons else "unknown"
    if verdict == "normal":
        hint = (
            f"Would escalate if P_normal dropped below theta={theta:.2f}, a novel DGA/probe string "
            f"appeared, or 1s periodicity exceeded 0.35."
        )
    elif reason == "tier0_rule":
        hint = (
            f"Removing the Tier-0 indicator matched by {', '.join(rule_ids)} would drop the deterministic "
            f"override and score the window via neural views (P_normal={p_normal:.2f})."
        )
    elif reason == "views_disagree":
        if dissenting_view == "strings" and top_strings:
            if len(top_strings) > 1:
                hint = (
                    f"Removing suspicious string '{_truncate(top_strings[0], 50)}' lowers text "
                    f"disagreement (D={disagreement_score:.2f}, contributory gate; clearing requires "
                    f"other strings/active gates to also pass)."
                )
            else:
                hint = (
                    f"Removing suspicious string '{_truncate(top_strings[0], 55)}' lowers text "
                    f"disagreement (D={disagreement_score:.2f}, contributory gate; clearing requires "
                    f"other active gates/thresholds to also pass)."
                )
        else:
            if periodicity_peak >= 0.35:
                driver = f"periodic cadence (peak R={periodicity_peak:.2f})"
            elif byte_asymmetry is not None and abs(byte_asymmetry) >= 0.5:
                driver = f"strong byte asymmetry (asym={byte_asymmetry:+.2f})"
            elif n_events >= 100:
                driver = f"high-rate flow burst ({n_events} events)"
            elif n_events > 0:
                driver = f"anomalous flow/raster structure ({n_events} events)"
            else:
                driver = "anomalous traffic structure"
            hint = (
                f"Eliminating the {driver} lowers {dissenting_view or 'traffic'} view "
                f"disagreement (D={disagreement_score:.2f}, contributory gate; clearing requires "
                f"other active gates/thresholds to also pass)."
            )
    elif reason == "ood_knn":
        lam = f"{lambda_ood:.2f}" if lambda_ood is not None else "threshold"
        hint = (
            f"Bringing traffic embedding distance d_knn from {ood_knn_distance:.2f} below {lam} "
            f"clears this contributory OOD gate (clearing requires other active gates/thresholds "
            f"to also pass)."
        )
    elif reason == "attack_above_tau_m":
        hint = (
            f"Reducing {family or 'attack'} class probability below tau_m={tau_m:.2f} would downgrade "
            f"this verdict from malicious to anomalous review."
        )
    else:
        hint = (
            f"Raising calibrated P_normal from {p_normal:.2f} above theta={theta:.2f} without OOD or "
            f"string conflict would clear the escalation to normal."
        )
    return _truncate(hint, 300)


# ---------------------------------------------------------------- 25-window retrieval validation benchmark


class RetrievalBenchmarkCase(StrictModel):
    """One hand-checked Zeek host-window scenario for ATT&CK v19.2 Hit@3 verification."""

    case_id: str
    expected_prefixes: list[str]
    verdict: str
    reasons: list[str]
    family: str | None = None
    tactic: str | None = None
    dominant_service: str | None = None
    top_resp_p: int | None = None
    n_events: int = 20
    distinct_peers: int = 1
    top_strings: list[str] = []
    dissenting_view: str | None = None
    periodicity_peak: float = 0.0
    rule_ids: list[str] = []


BENCHMARK_25_WINDOWS: list[RetrievalBenchmarkCase] = [
    RetrievalBenchmarkCase(
        case_id="W01_nmap_portscan",
        expected_prefixes=["T1595", "T1046"],
        verdict="malicious",
        reasons=["tier0_rule"],
        family="scanning",
        tactic="TA0043 Reconnaissance",
        dominant_service="-",
        top_resp_p=80,
        n_events=220,
        distinct_peers=12,
        top_strings=["[ua] Mozilla/5.0 (compatible; Nmap Scripting Engine)"],
        rule_ids=["R001"],
    ),
    RetrievalBenchmarkCase(
        case_id="W02_masscan_sweep",
        expected_prefixes=["T1595", "T1046"],
        verdict="malicious",
        reasons=["attack_above_tau_m"],
        family="scanning",
        tactic="TA0043 Reconnaissance",
        dominant_service="-",
        top_resp_p=443,
        n_events=500,
        distinct_peers=64,
    ),
    RetrievalBenchmarkCase(
        case_id="W03_nikto_web_scan",
        expected_prefixes=["T1595", "T1190"],
        verdict="malicious",
        reasons=["tier0_rule"],
        family="scanning",
        tactic="TA0043 Reconnaissance",
        dominant_service="http",
        top_resp_p=80,
        n_events=180,
        distinct_peers=1,
        top_strings=["[ua] Nikto/2.1.6", "[uri] /admin/panel"],
        rule_ids=["R001"],
    ),
    RetrievalBenchmarkCase(
        case_id="W04_ssh_brute_hydra",
        expected_prefixes=["T1110"],
        verdict="malicious",
        reasons=["tier0_rule"],
        family="password",
        tactic="TA0006 Credential Access",
        dominant_service="ssh",
        top_resp_p=22,
        n_events=140,
        distinct_peers=1,
        top_strings=["[ua] Hydra v9.1"],
        rule_ids=["R002"],
    ),
    RetrievalBenchmarkCase(
        case_id="W05_ftp_password_guess",
        expected_prefixes=["T1110"],
        verdict="malicious",
        reasons=["attack_above_tau_m"],
        family="password",
        tactic="TA0006 Credential Access",
        dominant_service="ftp",
        top_resp_p=21,
        n_events=95,
        distinct_peers=1,
    ),
    RetrievalBenchmarkCase(
        case_id="W06_http_login_spray",
        expected_prefixes=["T1110"],
        verdict="malicious",
        reasons=["attack_above_tau_m"],
        family="password",
        tactic="TA0006 Credential Access",
        dominant_service="http",
        top_resp_p=80,
        n_events=160,
        distinct_peers=1,
        top_strings=["[uri] /wp-login.php"],
    ),
    RetrievalBenchmarkCase(
        case_id="W07_sqlmap_injection",
        expected_prefixes=["T1190"],
        verdict="malicious",
        reasons=["tier0_rule"],
        family="injection",
        tactic="TA0001 Initial Access",
        dominant_service="http",
        top_resp_p=80,
        n_events=85,
        distinct_peers=1,
        top_strings=["[ua] sqlmap/1.4.7", "[uri] /items?id=1' OR '1'='1"],
        rule_ids=["R003"],
    ),
    RetrievalBenchmarkCase(
        case_id="W08_sqli_union_probe",
        expected_prefixes=["T1190"],
        verdict="anomalous",
        reasons=["views_disagree"],
        family=None,
        tactic=None,
        dominant_service="http",
        top_resp_p=80,
        n_events=25,
        distinct_peers=1,
        top_strings=["[uri] /products?id=1 UNION SELECT NULL,NULL--"],
        dissenting_view="strings",
    ),
    RetrievalBenchmarkCase(
        case_id="W09_xss_script_uri",
        expected_prefixes=["T1190", "T1059"],
        verdict="malicious",
        reasons=["attack_above_tau_m"],
        family="xss",
        tactic="TA0001 Initial Access",
        dominant_service="http",
        top_resp_p=80,
        n_events=45,
        distinct_peers=1,
        top_strings=["[uri] /search?q=<script>alert(1)</script>"],
    ),
    RetrievalBenchmarkCase(
        case_id="W10_path_traversal_probe",
        expected_prefixes=["T1190", "T1083"],
        verdict="anomalous",
        reasons=["views_disagree"],
        family=None,
        tactic=None,
        dominant_service="http",
        top_resp_p=80,
        n_events=30,
        distinct_peers=1,
        top_strings=["[uri] /download?file=../../../../etc/passwd"],
        dissenting_view="strings",
    ),
    RetrievalBenchmarkCase(
        case_id="W11_dos_http_flood",
        expected_prefixes=["T1498", "T1499"],
        verdict="malicious",
        reasons=["attack_above_tau_m"],
        family="dos",
        tactic="TA0040 Impact",
        dominant_service="http",
        top_resp_p=80,
        n_events=2400,
        distinct_peers=1,
    ),
    RetrievalBenchmarkCase(
        case_id="W12_ddos_syn_flood",
        expected_prefixes=["T1498", "T1499"],
        verdict="malicious",
        reasons=["attack_above_tau_m"],
        family="ddos",
        tactic="TA0040 Impact",
        dominant_service="-",
        top_resp_p=443,
        n_events=9000,
        distinct_peers=2,
    ),
    RetrievalBenchmarkCase(
        case_id="W13_dos_slowloris",
        expected_prefixes=["T1499", "T1498"],
        verdict="malicious",
        reasons=["attack_above_tau_m"],
        family="dos",
        tactic="TA0040 Impact",
        dominant_service="http",
        top_resp_p=80,
        n_events=1200,
        distinct_peers=1,
    ),
    RetrievalBenchmarkCase(
        case_id="W14_clinic_c2_dga_beacon",
        expected_prefixes=["T1568", "T1071", "T1573"],
        verdict="anomalous",
        reasons=["views_disagree"],
        family=None,
        tactic=None,
        dominant_service="ssl",
        top_resp_p=443,
        n_events=271,
        distinct_peers=14,
        top_strings=["[dns] xq9k2m7v4p1n.biz"],
        dissenting_view="strings",
        periodicity_peak=0.72,
    ),
    RetrievalBenchmarkCase(
        case_id="W15_tls_sni_dga_only",
        expected_prefixes=["T1568", "T1071", "T1573"],
        verdict="anomalous",
        reasons=["views_disagree"],
        family=None,
        tactic=None,
        dominant_service="ssl",
        top_resp_p=443,
        n_events=40,
        distinct_peers=4,
        top_strings=["[dns] qz8w3r5t9y2m.net"],
        dissenting_view="strings",
        periodicity_peak=0.55,
    ),
    RetrievalBenchmarkCase(
        case_id="W16_dns_dga_lookup_burst",
        expected_prefixes=["T1568", "T1071"],
        verdict="anomalous",
        reasons=["views_disagree"],
        family=None,
        tactic=None,
        dominant_service="dns",
        top_resp_p=53,
        n_events=60,
        distinct_peers=2,
        top_strings=["[dns] mnbvcxzlkjhg.top", "[dns] qwertyuiopas.xyz"],
        dissenting_view="strings",
    ),
    RetrievalBenchmarkCase(
        case_id="W17_backdoor_reverse_c2",
        expected_prefixes=["T1071", "T1573", "T1095", "T1105"],
        verdict="anomalous",
        reasons=["ood_knn"],
        family=None,
        tactic=None,
        dominant_service="ssl",
        top_resp_p=4444,
        n_events=35,
        distinct_peers=1,
    ),
    RetrievalBenchmarkCase(
        case_id="W18_ransomware_smb_encrypt",
        expected_prefixes=["T1486", "T1021"],
        verdict="anomalous",
        reasons=["ood_knn"],
        family=None,
        tactic=None,
        dominant_service="smb",
        top_resp_p=445,
        n_events=450,
        distinct_peers=8,
    ),
    RetrievalBenchmarkCase(
        case_id="W19_rdp_credential_spray",
        expected_prefixes=["T1110", "T1021"],
        verdict="malicious",
        reasons=["attack_above_tau_m"],
        family="password",
        tactic="TA0006 Credential Access",
        dominant_service="rdp",
        top_resp_p=3389,
        n_events=110,
        distinct_peers=2,
    ),
    RetrievalBenchmarkCase(
        case_id="W20_smb_lateral_movement",
        expected_prefixes=["T1021", "T1570", "T1486"],
        verdict="anomalous",
        reasons=["ood_knn"],
        family=None,
        tactic=None,
        dominant_service="smb",
        top_resp_p=445,
        n_events=90,
        distinct_peers=11,
    ),
    RetrievalBenchmarkCase(
        case_id="W21_unseen_port_discovery",
        expected_prefixes=["T1046", "T1595"],
        verdict="anomalous",
        reasons=["ood_knn"],
        family=None,
        tactic=None,
        dominant_service="-",
        top_resp_p=8080,
        n_events=150,
        distinct_peers=40,
    ),
    RetrievalBenchmarkCase(
        case_id="W22_unseen_high_vol_flood",
        expected_prefixes=["T1498", "T1499"],
        verdict="anomalous",
        reasons=["ood_knn"],
        family=None,
        tactic=None,
        dominant_service="-",
        top_resp_p=80,
        n_events=3500,
        distinct_peers=1,
    ),
    RetrievalBenchmarkCase(
        case_id="W23_periodic_beacon_no_dns",
        expected_prefixes=["T1071", "T1573", "T1095"],
        verdict="anomalous",
        reasons=["views_disagree"],
        family=None,
        tactic=None,
        dominant_service="ssl",
        top_resp_p=443,
        n_events=180,
        distinct_peers=5,
        dissenting_view="image",
        periodicity_peak=0.81,
    ),
    RetrievalBenchmarkCase(
        case_id="W24_patator_ssh_login",
        expected_prefixes=["T1110"],
        verdict="malicious",
        reasons=["tier0_rule"],
        family="password",
        tactic="TA0006 Credential Access",
        dominant_service="ssh",
        top_resp_p=22,
        n_events=80,
        distinct_peers=1,
        top_strings=["[ua] patator/0.9"],
        rule_ids=["R002"],
    ),
    RetrievalBenchmarkCase(
        case_id="W25_dns_protocol_tunnel",
        expected_prefixes=["T1071", "T1048", "T1568"],
        verdict="anomalous",
        reasons=["ood_knn"],
        family=None,
        tactic=None,
        dominant_service="dns",
        top_resp_p=53,
        n_events=320,
        distinct_peers=1,
        top_strings=["[dns] 7a9f2d8e4c1b6a5d.tunnel.example.org"],
        dissenting_view="strings",
    ),
]


def evaluate_loco_family_frequency_comparator(
    cases: list[RetrievalBenchmarkCase] | None = None,
    k: int = 3,
) -> dict[str, Any]:
    """Leave-one-case-out family-frequency comparator for the ATT&CK retrieval benchmark.

    For each held-out case ``i``, selects the top-``k`` most frequent expected parent technique IDs
    among the remaining ``N - 1`` cases sharing its supplied ``family`` (including ``family=None``
    as its own group), breaking ties alphabetically and backfilling any remaining slots from global
    leave-one-out frequency across all remaining cases.
    """
    from collections import Counter

    bench = cases or BENCHMARK_25_WINDOWS
    per_case: list[dict[str, Any]] = []
    for i, c in enumerate(bench):
        others = [o for j, o in enumerate(bench) if j != i]
        same_fam = [o for o in others if o.family == c.family]
        fam_freq = Counter(p for o in same_fam for p in o.expected_prefixes)
        top_k = [pid for pid, _ in sorted(fam_freq.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]
        if len(top_k) < k:
            global_freq = Counter(p for o in others for p in o.expected_prefixes)
            for pid, _ in sorted(global_freq.items(), key=lambda kv: (-kv[1], kv[0])):
                if pid not in top_k:
                    top_k.append(pid)
                if len(top_k) >= k:
                    break
        matched_rank = next(
            (
                rank
                for rank, pid in enumerate(top_k, start=1)
                if any(pid.startswith(p) for p in c.expected_prefixes)
            ),
            None,
        )
        per_case.append(
            {
                "case_id": c.case_id,
                "family": c.family,
                "family_supplied": c.family is not None,
                "expected": list(c.expected_prefixes),
                "retrieved": top_k,
                "hit": matched_rank is not None,
                "rank": matched_rank,
            }
        )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        hits = sum(1 for r in rows if r["hit"])
        rr = sum(1.0 / int(r["rank"]) for r in rows if r["rank"] is not None)
        return {
            "n_cases": n,
            "hits": hits,
            "hit_at_k": round(hits / n, 4) if n else None,
            "mrr_at_k": round(rr / n, 4) if n else None,
            "hit_case_ids": [str(r["case_id"]) for r in rows if r["hit"]],
            "miss_case_ids": [str(r["case_id"]) for r in rows if not r["hit"]],
        }

    sup_rows = [r for r in per_case if r["family_supplied"]]
    abs_rows = [r for r in per_case if not r["family_supplied"]]
    return {
        "method": (
            "Leave-one-case-out family-frequency comparator: top-k expected parent technique IDs among "
            "other N-1 cases with identical supplied family (incl. family=None group), ties broken "
            "alphabetically, global-frequency backfill when fewer than k prefixes exist in group."
        ),
        "k": k,
        "overall": _agg(per_case),
        "family_supplied": _agg(sup_rows),
        "family_absent": _agg(abs_rows),
        "details": per_case,
    }


def evaluate_retrieval_benchmark(
    retriever: EvidenceRetriever,
    cases: list[RetrievalBenchmarkCase] | None = None,
    k: int = 3,
) -> dict[str, Any]:
    """Evaluate Hit@k, MRR@k, and leave-one-case-out family-frequency comparator on the 25-window benchmark."""
    bench = cases or BENCHMARK_25_WINDOWS
    loco = evaluate_loco_family_frequency_comparator(bench, k=k)
    loco_by_id = {str(r["case_id"]): r for r in loco["details"]}
    hits = 0
    rr_sum = 0.0
    details: list[dict[str, Any]] = []
    for c in bench:
        res = retriever.retrieve_for_window(
            k=k,
            verdict=c.verdict,
            reasons=c.reasons,
            family=c.family,
            tactic=c.tactic,
            dominant_service=c.dominant_service,
            top_resp_p=c.top_resp_p,
            n_events=c.n_events,
            distinct_peers=c.distinct_peers,
            top_strings=c.top_strings,
            dissenting_view=c.dissenting_view,
            periodicity_peak=c.periodicity_peak,
            rule_ids=c.rule_ids,
        )
        got_ids = [r.ref_id for r in res]
        matched_rank = next(
            (
                rank
                for rank, rid in enumerate(got_ids, start=1)
                if any(rid.startswith(p) for p in c.expected_prefixes)
            ),
            None,
        )
        hit = matched_rank is not None
        if hit:
            hits += 1
            rr_sum += 1.0 / matched_rank
        loco_row = loco_by_id[c.case_id]
        details.append(
            {
                "case_id": c.case_id,
                "family": c.family,
                "family_supplied": c.family is not None,
                "expected": c.expected_prefixes,
                "retrieved": got_ids,
                "hit": hit,
                "rank": matched_rank,
                "loco_retrieved": loco_row["retrieved"],
                "loco_hit": loco_row["hit"],
                "loco_rank": loco_row["rank"],
            }
        )

    def _split_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        r_hits = sum(1 for r in rows if r["hit"])
        r_rr = sum(1.0 / int(r["rank"]) for r in rows if r["rank"] is not None)
        l_hits = sum(1 for r in rows if r["loco_hit"])
        l_rr = sum(1.0 / int(r["loco_rank"]) for r in rows if r["loco_rank"] is not None)
        r_rate = round(r_hits / n, 4) if n else None
        l_rate = round(l_hits / n, 4) if n else None
        return {
            "n_cases": n,
            "retriever_hits": r_hits,
            "retriever_hit_at_k": r_rate,
            "retriever_mrr_at_k": round(r_rr / n, 4) if n else None,
            "loco_comparator_hits": l_hits,
            "loco_comparator_hit_at_k": l_rate,
            "loco_comparator_mrr_at_k": round(l_rr / n, 4) if n else None,
            "gain_hits_over_loco": r_hits - l_hits,
            "gain_hit_at_k_over_loco": round(r_rate - l_rate, 4)
            if (r_rate is not None and l_rate is not None)
            else None,
            "retriever_hit_case_ids": [str(r["case_id"]) for r in rows if r["hit"]],
            "retriever_miss_case_ids": [str(r["case_id"]) for r in rows if not r["hit"]],
            "loco_hit_case_ids": [str(r["case_id"]) for r in rows if r["loco_hit"]],
            "loco_miss_case_ids": [str(r["case_id"]) for r in rows if not r["loco_hit"]],
        }

    by_family_avail = {
        "family_supplied": _split_summary([d for d in details if d["family_supplied"]]),
        "family_absent": _split_summary([d for d in details if not d["family_supplied"]]),
        "overall": _split_summary(details),
    }
    return {
        "n_cases": len(bench),
        "k": k,
        "hit_at_k": round(hits / len(bench), 4) if bench else 0.0,
        "mrr_at_k": round(rr_sum / len(bench), 4) if bench else 0.0,
        "hits": hits,
        "by_family_availability": by_family_avail,
        "loco_family_frequency_comparator": {
            "method": loco["method"],
            "k": k,
            "overall": loco["overall"],
            "family_supplied": loco["family_supplied"],
            "family_absent": loco["family_absent"],
        },
        "details": details,
    }
