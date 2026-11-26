"""Tier-1 fast recall screener (Tier1MLP) and hard beacon/string bypass guard (Spec §3.4, §5.4).

Operates on 32 cheap O(N) window aggregate features (including the 1s periodicity-peak scalar from Modality 3) so
it shares the registered ``windows`` ledger cleanly (D-TIER1-WINDOW). The hard bypass guard guarantees that
Tier-1 NEVER short-circuits a window containing an uncached non-allowlisted string OR a periodicity peak > 0.35.
"""

from pathlib import Path

import numpy as np
import torch
from pydantic import Field
from safetensors.torch import load_file, save_file
from torch import nn

from trilens.data.windows import CONTEXT, event_feature_names
from trilens.utils.config import StrictModel

TIER1_N_IN = 32
TIER1_CONT_COUNT = 25  # 6 context + 1 periodicity_peak + 18 continuous mean/max stats; last 7 are [0,1] rates
PERIODICITY_BYPASS_THRESHOLD = 0.35
TIER1_SD_FLOOR = 0.1
TIER1_CLIP = 10.0

_RATE_COLS = (
    "conn_state=SF",
    "conn_state=S0",
    "conn_state=REJ",
    "has_dns",
    "has_http",
    "has_ssl",
    "resp_private",
)


class Tier1Sidecar(StrictModel):
    """JSON sidecar for a Tier1MLP checkpoint."""

    arch: dict[str, int | float]
    epoch: int = Field(ge=0)
    val_auroc: float = Field(ge=0.0, le=1.0)
    config_hash: str
    seed: int = 7


def extract_tier1_features(
    events: list[np.ndarray],
    context: np.ndarray,
    periodicity_peak: np.ndarray | None = None,
) -> np.ndarray:
    """Build 32 cheap O(N) window aggregates for Tier1MLP.

    Layout (32 floats per window):
    - ``0..5``: 6 ``CONTEXT`` features (log_events, distinct peers/ports, log_span_s, log_strings).
    - ``6``: 1s periodicity peak scalar ``max_{tau in [15, 150]} R_a(tau)``.
    - ``7..15``: window means of the 9 core log-numeric event features (duration..dt).
    - ``16..24``: window maxima of the same 9 core log-numeric event features.
    - ``25..31``: 7 cheap protocol/outcome rates (frac_non_sf, frac_s0, frac_rej, has_dns, has_http,
      has_ssl, resp_private).

    Args:
        events: List of ``[T_i, F]`` float32 event arrays (one per window).
        context: ``[N, 6]`` float32 context array.
        periodicity_peak: Optional ``[N]`` float32 periodicity peaks (zeros if omitted).

    Returns:
        ``[N, 32]`` float32 feature matrix.
    """
    n = len(events)
    if n == 0:
        return np.zeros((0, TIER1_N_IN), dtype=np.float32)
    peaks = (
        np.zeros(n, dtype=np.float32)
        if periodicity_peak is None
        else np.asarray(periodicity_peak, dtype=np.float32).reshape(n)
    )
    fnames = event_feature_names()
    rate_idx = [fnames.index(c) for c in _RATE_COLS]

    out = np.zeros((n, TIER1_N_IN), dtype=np.float32)
    out[:, : len(CONTEXT)] = context[:, : len(CONTEXT)]
    out[:, 6] = peaks
    for i, ev in enumerate(events):
        core = ev[:, :9]  # duration, orig/resp bytes, pkts, ip_bytes, missed_bytes, dt
        out[i, 7:16] = core.mean(axis=0)
        out[i, 16:25] = core.max(axis=0)
        rates = ev[:, rate_idx].mean(axis=0)
        out[i, 25] = 1.0 - rates[0]  # frac_non_sf
        out[i, 26:32] = rates[1:]
    return out


class Tier1MLP(nn.Module):
    """Tier-1 fast recall screener (32 -> 256 -> 128 -> 1, ~0.04M scratch params)."""

    def __init__(
        self, n_in: int = TIER1_N_IN, hidden1: int = 256, hidden2: int = 128, dropout: float = 0.1
    ) -> None:
        """Build Tier1MLP with embedded continuous-only normalizer buffers."""
        super().__init__()
        self.arch = {"n_in": n_in, "hidden1": hidden1, "hidden2": hidden2, "dropout": dropout}
        self.register_buffer("mu", torch.zeros(n_in))
        self.register_buffer("sd", torch.ones(n_in))
        cont_mask = torch.zeros(n_in, dtype=torch.bool)
        cont_mask[: min(TIER1_CONT_COUNT, n_in)] = True
        self.register_buffer("cont_mask", cont_mask)
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden1),
            nn.LayerNorm(hidden1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.LayerNorm(hidden2),
            nn.GELU(),
            nn.Linear(hidden2, 1),
        )

    def set_normaliser(self, mu: np.ndarray, sd: np.ndarray, sd_floor: float = TIER1_SD_FLOOR) -> None:
        """Install train-split statistics for continuous columns only; binary rates remain raw in [0, 1]."""
        mu_c = np.zeros_like(mu, dtype=np.float32)
        sd_c = np.ones_like(sd, dtype=np.float32)
        mask = self.cont_mask.cpu().numpy()
        mu_c[mask] = np.asarray(mu, dtype=np.float32)[mask]
        sd_c[mask] = np.maximum(np.asarray(sd, dtype=np.float32)[mask], sd_floor)
        self.mu.copy_(torch.from_numpy(mu_c))
        self.sd.copy_(torch.from_numpy(sd_c))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Escalation logit per window ``[B]`` (higher = more likely attack / escalate to Tier 2)."""
        x_norm = torch.where(
            self.cont_mask,
            ((x - self.mu) / self.sd).clamp(-TIER1_CLIP, TIER1_CLIP),
            x.clamp(0.0, 1.0),
        )
        return self.net(x_norm).squeeze(-1)

    def save(self, path: Path, extra: dict[str, object]) -> None:
        """Persist weights (safetensors) and validated ``Tier1Sidecar`` JSON."""
        meta = Tier1Sidecar.model_validate({"arch": self.arch, **extra})
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in self.state_dict().items()}, str(path))
        path.with_suffix(".json").write_text(meta.model_dump_json(indent=1), encoding="utf-8", newline="\n")

    @classmethod
    def load(cls, path: Path) -> tuple[Tier1MLP, Tier1Sidecar]:
        """Strictly restore Tier1MLP in eval mode and its validated sidecar."""
        meta = Tier1Sidecar.model_validate_json(path.with_suffix(".json").read_text(encoding="utf-8"))
        model = cls(**meta.arch)
        model.load_state_dict(load_file(str(path)), strict=True)
        return model.eval(), meta


def detect_outbound_upload_nodns(
    events: list[np.ndarray],
    *,
    single_flow_bytes: float = 250_000.0,
    total_upload_bytes: float = 5_000_000.0,
    min_asym_ratio: float = 4.0,
) -> np.ndarray:
    """Detect direct-IP external outbound upload without DNS (exfiltration bypass guard for Tier-1).

    Flags a window when external flows without DNS (``resp_private == 0`` and ``has_dns == 0``) contain
    either a single strongly outbound flow (``orig_bytes >= single_flow_bytes`` and
    ``orig_bytes > min_asym_ratio * resp_bytes``) or aggregate external upload >= ``total_upload_bytes``
    with ``total_orig > min_asym_ratio * total_resp``.
    """
    n = len(events)
    if n == 0:
        return np.zeros((0,), dtype=bool)
    fnames = event_feature_names()
    i_ob = fnames.index("log_orig_bytes")
    i_rb = fnames.index("log_resp_bytes")
    i_rp = fnames.index("resp_private")
    i_dns = fnames.index("has_dns")
    flags = np.zeros(n, dtype=bool)
    for i, ev in enumerate(events):
        if len(ev) == 0:
            continue
        # Zeek joins dns.log on UDP/53 uid rather than the subsequent TCP/443 flow uid; skip guard if window has DNS.
        if (ev[:, i_dns] > 0.5).any():
            continue
        ext_nodns = (ev[:, i_rp] < 0.5) & (ev[:, i_dns] < 0.5)
        if not ext_nodns.any():
            continue
        ob = np.expm1(np.clip(ev[ext_nodns, i_ob].astype(np.float64), 0.0, 25.0))
        rb = np.expm1(np.clip(ev[ext_nodns, i_rb].astype(np.float64), 0.0, 25.0))
        big_single = (ob >= single_flow_bytes) & (ob > min_asym_ratio * np.maximum(rb, 1.0))
        if big_single.any():
            flags[i] = True
            continue
        tot_ob = float(ob.sum())
        tot_rb = float(rb.sum())
        if tot_ob >= total_upload_bytes and tot_ob > min_asym_ratio * max(tot_rb, 1.0):
            flags[i] = True
    return flags


def tier1_should_escalate(
    probs_escalate: np.ndarray,
    gamma_t1: float,
    periodicity_peak: np.ndarray,
    window_strings: list[list[str]],
    benign_string_cache: set[str] | None = None,
    periodicity_threshold: float = PERIODICITY_BYPASS_THRESHOLD,
    outbound_upload_nodns: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply Tier-1 gating with hard C2-beacon, uncached-string, and outbound-upload-without-DNS bypass guards.

    A window is ALWAYS escalated to Tier 2 (never short-circuited as ``tier1_filtered``) if:
    1. It contains any non-allowlisted string absent from ``benign_string_cache`` (pass ``A002``-filtered strings).
    2. Its 1s periodicity-peak scalar exceeds ``periodicity_threshold`` (default ``0.35``).
    3. ``outbound_upload_nodns[i]`` is ``True`` (external outbound upload without DNS exfiltration guard).
    4. Its Tier1MLP probability ``probs_escalate[i] >= gamma_t1``.

    Returns:
        ``(escalate [N] bool, trigger [N] object)`` where ``trigger[i]`` is ``None`` if filtered early, else
        ``"uncached_string"``, ``"periodicity_peak"``, ``"outbound_upload_nodns"``, or ``"tier1_score"``.
    """
    n = len(probs_escalate)
    cache = benign_string_cache or set()
    escalate = np.zeros(n, dtype=bool)
    trigger = np.full(n, None, dtype=object)
    for i in range(n):
        strs = window_strings[i]
        has_uncached = any(s not in cache for s in strs) if strs else False
        if has_uncached:
            escalate[i] = True
            trigger[i] = "uncached_string"
        elif float(periodicity_peak[i]) > periodicity_threshold:
            escalate[i] = True
            trigger[i] = "periodicity_peak"
        elif outbound_upload_nodns is not None and bool(outbound_upload_nodns[i]):
            escalate[i] = True
            trigger[i] = "outbound_upload_nodns"
        elif float(probs_escalate[i]) >= gamma_t1:
            escalate[i] = True
            trigger[i] = "tier1_score"
    return escalate, trigger
