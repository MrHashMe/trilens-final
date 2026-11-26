"""String classifier (Modality 2): fine-tuned ``all-MiniLM-L6-v2`` (22.71M, 384-d) & ModernBERT+LoRA comparator.

Stage-1 Modality 2 trains EXCLUSIVELY on the registered ``strings`` + ``hard_neg_strings`` corpus (NEVER on
TON_IoT window labels — Spec §3.3). Exposes frozen embeddings + raw malicious logits for LRU caching and
parameter-free length-penalized calibrated window aggregation:
``l_win = max(l_i) - beta * log(m)``, ``q_text = sigmoid(l_win)``, ``z_text_raw = sum(softmax(l)_i * e_i)``.

In v1.1.0, ``MiniLMTextClassifier`` (22.71M, last-2-layers + head fine-tuned, 384-d mean-pooled embedding) is
the production Modality-2 backbone (5x faster, 82% smaller, higher Tranco precision & AUROC), while
``ModernBERT-base + LoRA`` (151.28M, 768-d) is retained for A8/E1 heavy-backbone ablation comparisons.
"""

import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from pydantic import Field
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerBase
from transformers.utils import logging as hf_logging

from trilens.utils.config import FinetuneConfig, StrictModel

# PEFT TaskType.SEQ_CLS already saves ["classifier", "score"]; specifying only ["head"] fixes the duplicate
# "classifier" entry in adapter_config.json (Spec §2.6).
MODULES_TO_SAVE = ["head"]
MODERNBERT_EMBED_DIM = 768
MINILM_EMBED_DIM = 384
TEXT_EMBED_DIM = MODERNBERT_EMBED_DIM


class MiniLMTextSidecar(StrictModel):
    """JSON sidecar for a fine-tuned ``MiniLMTextClassifier`` checkpoint."""

    backbone: Literal["minilm"] = "minilm"
    base_dir: str
    embed_dim: int = Field(default=MINILM_EMBED_DIM, ge=32, le=2048)
    dropout: float = Field(default=0.1, ge=0.0, lt=1.0)
    unfreeze_layers: int = Field(default=2, ge=0, le=12)
    max_length: int = Field(default=64, ge=8, le=512)
    epoch: float = Field(ge=0.0)
    val_auroc: float = Field(ge=0.0, le=1.0)
    val_f1: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int = 7
    config_hash: str


def load_tokenizer(base_dir: Path) -> PreTrainedTokenizerBase:
    """Tokenizer from the pinned local snapshot (strictly offline)."""
    return AutoTokenizer.from_pretrained(base_dir.as_posix(), local_files_only=True)


def load_base(base_dir: Path) -> torch.nn.Module:
    """ModernBERT-base with a fresh 2-way sequence-classification head (benign/malicious)."""
    return AutoModelForSequenceClassification.from_pretrained(
        base_dir.as_posix(),
        num_labels=2,
        local_files_only=True,
        attn_implementation="sdpa",
        dtype=torch.float32,
    )


def build_lora(cfg: FinetuneConfig, lora_r: int | None = None, lora_alpha: int | None = None) -> PeftModel:
    """Base model wrapped with LoRA adapters; only LoRA weights and the classification head train."""
    r = lora_r if lora_r is not None else cfg.lora_r
    alpha = lora_alpha if lora_alpha is not None else (2 * r if lora_r is not None else cfg.lora_alpha)
    lora = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=r,
        lora_alpha=alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.target_modules),
        modules_to_save=list(MODULES_TO_SAVE),
    )
    prev = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        base = load_base(cfg.base_dir)
    finally:
        hf_logging.set_verbosity(prev)
    return get_peft_model(base, lora)


def save_lora(model: PeftModel, out_dir: Path) -> Path:
    """Save LoRA adapter weights and POSIX-normalize ``base_model_name_or_path`` in ``adapter_config.json``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    cfg_path = out_dir / "adapter_config.json"
    if cfg_path.exists():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(data.get("base_model_name_or_path"), str):
            data["base_model_name_or_path"] = data["base_model_name_or_path"].replace("\\", "/")
        if isinstance(data.get("modules_to_save"), list):
            data["modules_to_save"] = list(dict.fromkeys(data["modules_to_save"]))
        cfg_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out_dir


def load_lora(cfg: FinetuneConfig, adapter_dir: Path, lora_r: int | None = None) -> PeftModel:
    """Rebuild the LoRA model and load a saved adapter strictly; returns the model in eval mode."""
    cfg_path = adapter_dir / "adapter_config.json"
    r = lora_r
    alpha = None
    if r is None and cfg_path.exists():
        acfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        r = int(acfg.get("r", cfg.lora_r))
        alpha = int(acfg.get("lora_alpha", cfg.lora_alpha))
    model = build_lora(cfg, lora_r=r, lora_alpha=alpha)
    state = load_file(str(adapter_dir / "adapter_model.safetensors"))
    expected = set(get_peft_model_state_dict(model).keys())
    if set(state) != expected:
        raise RuntimeError(
            f"adapter keys mismatch: missing {sorted(expected - set(state))[:3]}, "
            f"unexpected {sorted(set(state) - expected)[:3]}"
        )
    result = set_peft_model_state_dict(model, state)
    if result.unexpected_keys:
        raise RuntimeError(f"unexpected adapter keys: {result.unexpected_keys[:3]}")
    logger.bind(adapter=adapter_dir.as_posix(), tensors=len(state)).info(
        "LoRA adapter and classifier head restored"
    )
    return model.eval()


def model_embed_dim(model: torch.nn.Module | None) -> int:
    """Infer text embedding width (384 for ``MiniLMTextClassifier``, 768 for ModernBERT)."""
    if isinstance(model, MiniLMTextClassifier):
        return int(model.embed_dim)
    cfg_obj = getattr(model, "config", None)
    if cfg_obj is not None and hasattr(cfg_obj, "hidden_size"):
        return int(cfg_obj.hidden_size)
    return TEXT_EMBED_DIM


@torch.inference_mode()
def score_and_embed_strings(
    model: torch.nn.Module,
    tok: PreTrainedTokenizerBase,
    texts: list[str],
    max_length: int,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(raw_log_odds [N], embeddings [N, D])`` per string for MiniLM (384-d) or ModernBERT (768-d).

    ``raw_log_odds`` is ``logits[:, 1] - logits[:, 0]`` so ``sigmoid(raw_log_odds) == softmax(logits)[:, 1]``
    and scalar calibration ``l_cal = raw_log_odds / T_text + b_text`` applies directly.
    """
    dim = model_embed_dim(model)
    if not texts:
        return np.zeros((0,), dtype=np.float32), np.zeros((0, dim), dtype=np.float32)
    logits_parts: list[np.ndarray] = []
    emb_parts: list[np.ndarray] = []
    is_minilm = isinstance(model, MiniLMTextClassifier)
    for i in range(0, len(texts), batch_size):
        enc = tok(
            texts[i : i + batch_size],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        if is_minilm:
            lg, pooled = model(enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids"))
            lg = lg.float()
            log_odds = (lg[:, 1] - lg[:, 0]).cpu().numpy().astype(np.float32)
            emb = pooled.float().cpu().numpy().astype(np.float32)
        else:
            out = model(**enc, output_hidden_states=True)
            lg = out.logits.float()
            log_odds = (lg[:, 1] - lg[:, 0]).cpu().numpy().astype(np.float32)
            emb = out.hidden_states[-1][:, 0, :].float().cpu().numpy().astype(np.float32)
        logits_parts.append(log_odds)
        emb_parts.append(emb)
    return np.concatenate(logits_parts, axis=0), np.concatenate(emb_parts, axis=0)


@torch.inference_mode()
def score_strings(
    model: torch.nn.Module,
    tok: PreTrainedTokenizerBase,
    texts: list[str],
    max_length: int,
    batch_size: int = 64,
) -> list[float]:
    """P(malicious) per string for MiniLM or ModernBERT; one string per sequence (no packing)."""
    out: list[float] = []
    is_minilm = isinstance(model, MiniLMTextClassifier)
    for i in range(0, len(texts), batch_size):
        enc = tok(
            texts[i : i + batch_size],
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        if is_minilm:
            lg, _ = model(enc["input_ids"], enc["attention_mask"], enc.get("token_type_ids"))
        else:
            lg = model(**enc).logits
        out += torch.softmax(lg.float(), dim=-1)[:, 1].tolist()
    return out


class StringLRUCache:
    """Bounded LRU cache mapping normalized string -> ``(raw_log_odds, cls_embedding)`` with hit-rate stats."""

    def __init__(self, maxsize: int = 65_536) -> None:
        """Initialize empty LRU cache."""
        self.maxsize = maxsize
        self._store: OrderedDict[str, tuple[float, np.ndarray]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> tuple[float, np.ndarray] | None:
        """Fetch entry (marking recently used) or return ``None``."""
        val = self._store.get(key)
        if val is None:
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return val

    def put(self, key: str, logit: float, embedding: np.ndarray) -> None:
        """Insert or refresh an entry, evicting oldest entries beyond ``maxsize``."""
        self._store[key] = (float(logit), np.asarray(embedding, dtype=np.float32))
        self._store.move_to_end(key)
        while len(self._store) > self.maxsize:
            self._store.popitem(last=False)

    def __contains__(self, key: str) -> bool:
        """Membership check without mutating hit/miss statistics."""
        return key in self._store

    def __len__(self) -> int:
        """Number of cached strings."""
        return len(self._store)

    def clear(self) -> None:
        """Clear cache entries and reset hit/miss counters."""
        self._store.clear()
        self.hits = 0
        self.misses = 0

    @property
    def hit_rate(self) -> float:
        """Fraction of ``get()`` lookups satisfied from cache."""
        total = self.hits + self.misses
        return float(self.hits / total) if total else 0.0

    def score_prob(self, key: str, default: float = 0.0) -> float:
        """Return raw ``sigmoid(logit)`` for a cached string without counting a lookup."""
        val = self._store.get(key)
        if val is None:
            return default
        lg = val[0]
        return float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, lg)))))


def aggregate_window_text(
    raw_logits: np.ndarray,
    embeddings: np.ndarray,
    temperature: float = 1.0,
    bias: float = 0.0,
    beta: float = 0.0,
    embed_dim: int = TEXT_EMBED_DIM,
) -> tuple[float, float, np.ndarray]:
    """Parameter-free length-penalized calibrated window text aggregation (Spec §3.3).

    Computes calibrated string log-odds ``l_i = raw_logits_i / temperature + bias`` and:
    - ``l_win = max(l_i) - beta * log(m)`` (length penalty prevents multi-string benign FPR inflation),
    - ``q_text = sigmoid(l_win)``,
    - ``z_text_raw = sum_i softmax(l)_i * e_i`` (parameter-free pooling; zero Stage-1 TON_IoT params!).

    Args:
        raw_logits: ``[m]`` raw binary log-odds for the ``m`` distinct non-allowlisted strings in the window.
        embeddings: ``[m, D]`` frozen CLS embeddings aligned with ``raw_logits``.
        temperature: Scalar calibration temperature ``T_text > 0`` fitted on ``strings val``.
        bias: Scalar calibration bias ``b_text`` fitted on ``strings val``.
        beta: Length penalty coefficient ``>= 0`` tuned on LOFO validation.
        embed_dim: Output embedding width when ``m == 0``.

    Returns:
        ``(q_text, l_win, z_text_raw)``; returns ``(nan, nan, zeros[embed_dim])`` when ``m == 0``.
    """
    m = len(raw_logits)
    if m == 0:
        return float("nan"), float("nan"), np.zeros(embed_dim, dtype=np.float32)
    cal = np.asarray(raw_logits, dtype=np.float64) / float(temperature) + float(bias)
    l_win = float(np.max(cal) - float(beta) * math.log(m))
    q_text = float(1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, l_win)))))
    shifted = cal - np.max(cal)
    weights = np.exp(shifted)
    weights = (weights / np.sum(weights)).astype(np.float32)
    z_text_raw = (weights[:, None] * np.asarray(embeddings, dtype=np.float32)).sum(axis=0)
    return q_text, l_win, z_text_raw.astype(np.float32)


# ---------------------------------------------------------------- Production compact MiniLM text backbone


class MiniLMTextClassifier(nn.Module):
    """Production 22.71M fine-tuned text backbone (``all-MiniLM-L6-v2`` via ``transformers``, 384-d mean-pooled)."""

    def __init__(self, base_dir: Path, dropout: float = 0.1, unfreeze_layers: int = 2) -> None:
        """Load local ``all-MiniLM-L6-v2`` encoder, freeze early layers, and attach a 2-way classification head.

        Args:
            base_dir: Pinned local ``models/all-minilm-l6-v2`` directory.
            dropout: Classification head dropout probability.
            unfreeze_layers: Number of top transformer layers to fine-tune (``2`` = last 2 layers + head;
                ``0`` = frozen backbone + linear head for A8; ``>= 6`` = full fine-tune).
        """
        super().__init__()
        self.base_dir = base_dir.as_posix()
        self.dropout_p = float(dropout)
        self.unfreeze_layers = int(unfreeze_layers)
        prev = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()
        try:
            self.encoder = AutoModel.from_pretrained(
                self.base_dir, local_files_only=True, dtype=torch.float32
            )
        finally:
            hf_logging.set_verbosity(prev)
        hidden = int(self.encoder.config.hidden_size)
        self.embed_dim = hidden
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden, 2)
        self.configure_trainable_layers(self.unfreeze_layers)

    def configure_trainable_layers(self, unfreeze_layers: int) -> None:
        """Freeze encoder except the last ``unfreeze_layers`` transformer blocks (and always keep head trainable)."""
        self.unfreeze_layers = int(unfreeze_layers)
        layers = getattr(getattr(self.encoder, "encoder", None), "layer", None)
        n_layers = len(layers) if layers is not None else 0
        if n_layers == 0 or unfreeze_layers >= n_layers:
            for p in self.encoder.parameters():
                p.requires_grad_(True)
        else:
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            if unfreeze_layers > 0:
                for layer in layers[-unfreeze_layers:]:
                    for p in layer.parameters():
                        p.requires_grad_(True)
        for p in self.classifier.parameters():
            p.requires_grad_(True)

    def _mean_pool(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).to(last_hidden.dtype)
        return (last_hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(logits [B, 2], mean_pooled_emb [B, 384] L2-normed)``."""
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        out = self.encoder(**kwargs)
        pooled = self._mean_pool(out.last_hidden_state, attention_mask)
        logits = self.classifier(self.dropout(pooled))
        return logits, F.normalize(pooled, dim=-1)

    def save(self, path: Path, extra: dict[str, object] | None = None) -> None:
        """Save compact MiniLM classifier weights to safetensors and optional validated ``MiniLMTextSidecar`` JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.contiguous() for k, v in self.state_dict().items()}, str(path))
        if extra is not None:
            meta = MiniLMTextSidecar.model_validate(
                {
                    "base_dir": self.base_dir,
                    "embed_dim": self.embed_dim,
                    "dropout": self.dropout_p,
                    "unfreeze_layers": self.unfreeze_layers,
                    **extra,
                }
            )
            path.with_suffix(".json").write_text(
                meta.model_dump_json(indent=1) + "\n", encoding="utf-8", newline="\n"
            )

    @classmethod
    def load(cls, base_dir: Path, path: Path) -> MiniLMTextClassifier:
        """Restore compact MiniLM classifier weights strictly in eval mode."""
        model, _ = cls.load_with_meta(base_dir, path)
        return model

    @classmethod
    def load_with_meta(
        cls, base_dir: Path, path: Path
    ) -> tuple[MiniLMTextClassifier, MiniLMTextSidecar | None]:
        """Restore compact MiniLM classifier in eval mode alongside its optional validated sidecar."""
        sidecar_p = path.with_suffix(".json")
        meta: MiniLMTextSidecar | None = None
        dropout = 0.1
        unfreeze = 2
        if sidecar_p.is_file():
            meta = MiniLMTextSidecar.model_validate_json(sidecar_p.read_text(encoding="utf-8"))
            dropout = meta.dropout
            unfreeze = meta.unfreeze_layers
        model = cls(base_dir, dropout=dropout, unfreeze_layers=unfreeze)
        model.load_state_dict(load_file(str(path)), strict=True)
        return model.eval(), meta
