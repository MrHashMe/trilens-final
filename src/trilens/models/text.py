"""String classifier: ModernBERT-base (pretrained, local files only) + LoRA on the fused QKV projection.

Loads only from a local directory (never a Hub id), with SDPA attention named explicitly. The adapter is loaded
strictly: any missing or unexpected adapter key raises instead of silently leaving a head at random init.
"""

from pathlib import Path

import torch
from loguru import logger
from peft import (
    LoraConfig,
    PeftModel,
    TaskType,
    get_peft_model,
    get_peft_model_state_dict,
    set_peft_model_state_dict,
)
from safetensors.torch import load_file
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PreTrainedTokenizerBase
from transformers.utils import logging as hf_logging

from trilens.utils.config import FinetuneConfig

MODULES_TO_SAVE = ["head", "classifier"]


def load_tokenizer(base_dir: Path) -> PreTrainedTokenizerBase:
    """Tokenizer from the pinned local snapshot."""
    return AutoTokenizer.from_pretrained(str(base_dir), local_files_only=True)


def load_base(base_dir: Path) -> torch.nn.Module:
    """ModernBERT-base with a fresh 2-way sequence-classification head (benign/malicious)."""
    return AutoModelForSequenceClassification.from_pretrained(
        str(base_dir), num_labels=2, local_files_only=True, attn_implementation="sdpa", dtype=torch.float32)


def build_lora(cfg: FinetuneConfig) -> PeftModel:
    """Base model wrapped with LoRA adapters; only LoRA weights and the classification head train."""
    lora = LoraConfig(task_type=TaskType.SEQ_CLS, r=cfg.lora_r, lora_alpha=cfg.lora_alpha,
                      lora_dropout=cfg.lora_dropout, target_modules=list(cfg.target_modules),
                      modules_to_save=MODULES_TO_SAVE)
    # The base load report lists the new classifier as MISSING: training learns it and load_lora restores it.
    prev = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        base = load_base(cfg.base_dir)
    finally:
        hf_logging.set_verbosity(prev)
    return get_peft_model(base, lora)


def load_lora(cfg: FinetuneConfig, adapter_dir: Path) -> PeftModel:
    """Rebuild the LoRA model and load a saved adapter strictly; returns the model in eval mode."""
    model = build_lora(cfg)
    state = load_file(str(adapter_dir / "adapter_model.safetensors"))
    expected = set(get_peft_model_state_dict(model).keys())
    if set(state) != expected:
        raise RuntimeError(f"adapter keys mismatch: missing {sorted(expected - set(state))[:3]}, "
                           f"unexpected {sorted(set(state) - expected)[:3]}")
    result = set_peft_model_state_dict(model, state)
    if result.unexpected_keys:
        raise RuntimeError(f"unexpected adapter keys: {result.unexpected_keys[:3]}")
    logger.bind(adapter=adapter_dir.as_posix(), tensors=len(state)).info("LoRA adapter and classifier head restored")
    return model.eval()


@torch.inference_mode()
def score_strings(model: torch.nn.Module, tok: PreTrainedTokenizerBase, texts: list[str], max_length: int,
                  batch_size: int = 64) -> list[float]:
    """P(malicious) per string; one string per sequence with a plain padding mask (no packing)."""
    out: list[float] = []
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i: i + batch_size], truncation=True, max_length=max_length, padding=True, return_tensors="pt")
        out += torch.softmax(model(**enc).logits.float(), dim=-1)[:, 1].tolist()
    return out
