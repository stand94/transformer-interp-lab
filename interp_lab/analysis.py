"""Model loading and attention extraction for the interactive explorer.

This module is deliberately independent from Streamlit. It loads GPT-2 Small
through TransformerLens 4.5's TransformerBridge, runs one forward pass with
hooks on attention patterns only, and returns NumPy arrays + plain dataclasses
that can be unit-tested or reused by another UI (FastAPI, CLI, notebooks).
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_HF_HOME = PROJECT_ROOT / ".cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(LOCAL_HF_HOME))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
if (LOCAL_HF_HOME / "hub" / "models--gpt2").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformer_lens import TransformerBridge

MODEL_NAME = "gpt2"
NUM_LAYERS = 12
NUM_HEADS = 12
D_MODEL = 768
D_HEAD = 64
BOS_TOKEN_ID = 50256
DEFAULT_MAX_TOKENS = 48


@dataclass(frozen=True)
class HeadScore:
    """Result from Experiment 02 (8 random repeated sequences of 12 words)."""

    layer: int
    head: int
    mean_induction_score: float
    std_induction_score: float


@dataclass(frozen=True)
class NextToken:
    token: str
    token_id: int
    probability: float
    logit: float


@dataclass
class PromptAnalysis:
    prompt: str
    tokens: list[str]
    token_ids: list[int]
    patterns: np.ndarray = field(repr=False)  # (layers, heads, queries, keys)
    next_tokens: list[NextToken]
    elapsed_ms: float
    device: str
    truncated: bool = False

    @property
    def seq_len(self) -> int:
        return len(self.tokens)


TOP_INDUCTION_CANDIDATES: tuple[HeadScore, ...] = (
    HeadScore(5, 5, 0.8982, 0.0152),
    HeadScore(6, 9, 0.8439, 0.0370),
    HeadScore(5, 1, 0.8237, 0.0345),
    HeadScore(7, 10, 0.7891, 0.0467),
    HeadScore(7, 2, 0.6352, 0.0398),
)

# L4.H11: previous-token attention score = 0.9864, induction score = 0.0.
PREVIOUS_TOKEN_HEAD = HeadScore(4, 11, 0.0, 0.0)


def load_model(device: str | None = None) -> TransformerBridge:
    """Load the cached pretrained GPT-2 Small model in inference mode."""

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TransformerBridge.boot_transformers(MODEL_NAME, device=device, dtype=torch.float32)
    model.eval()
    return model


def model_device(model: TransformerBridge) -> str:
    """Return a human-readable string for the device holding model parameters."""

    return str(next(model.parameters()).device)


def _display_tokens(model: TransformerBridge, tokens: torch.Tensor) -> list[str]:
    """Convert token ids to readable pieces, decoding one piece at a time."""

    labels: list[str] = []
    for token_id in tokens[0].tolist():
        if token_id == BOS_TOKEN_ID:
            labels.append("<bos>")
        else:
            piece = model.tokenizer.decode([token_id], clean_up_tokenization_spaces=False)
            labels.append(piece.replace("\n", "\\n").replace("\t", "\\t"))
    return labels


@torch.no_grad()
def analyze_prompt(
    model: TransformerBridge,
    prompt: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    top_k: int = 5,
) -> PromptAnalysis:
    """Run GPT-2 Small once and collect all attention patterns plus next-token probabilities.

    ``max_tokens`` counts the leading BOS token. Longer prompts are truncated to
    keep the interactive heatmaps readable and memory use bounded.
    """

    prompt = prompt.strip()
    if not prompt:
        raise ValueError("Prompt must not be empty.")
    if max_tokens < 2:
        raise ValueError("max_tokens must be at least 2.")

    started = time.perf_counter()
    tokens = model.to_tokens(prompt)
    truncated = tokens.shape[1] > max_tokens
    if truncated:
        tokens = tokens[:, :max_tokens].contiguous()
    token_ids = [int(x) for x in tokens[0].tolist()]
    labels = _display_tokens(model, tokens)

    # Only keep attention patterns in the activation cache; logits are still returned.
    logits, cache = model.run_with_cache(
        tokens,
        names_filter=lambda name: name.endswith("attn.hook_pattern"),
    )
    pattern_keys = [f"blocks.{layer}.attn.hook_pattern" for layer in range(NUM_LAYERS)]
    missing = [key for key in pattern_keys if key not in cache.cache_dict]
    if missing:
        raise RuntimeError(f"Expected attention patterns missing from cache: {missing[:3]}")

    patterns = []
    for key in pattern_keys:
        arr = cache[key][0].detach().float().cpu().numpy()
        patterns.append(arr)
    patterns_np = np.stack(patterns, axis=0).astype(np.float32)
    if patterns_np.shape != (NUM_LAYERS, NUM_HEADS, len(token_ids), len(token_ids)):
        raise RuntimeError(f"Unexpected pattern shape: {patterns_np.shape}")

    last_logits = logits[0, -1, :].float()
    probabilities = torch.softmax(last_logits, dim=-1)
    top_probs, top_ids = torch.topk(probabilities, k=min(top_k, probabilities.numel()))
    next_tokens = [
        NextToken(
            token=model.tokenizer.decode([int(token_id)]),
            token_id=int(token_id),
            probability=float(prob),
            logit=float(last_logits[int(token_id)].item()),
        )
        for prob, token_id in zip(top_probs, top_ids)
    ]
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return PromptAnalysis(
        prompt=prompt,
        tokens=labels,
        token_ids=token_ids,
        patterns=patterns_np,
        next_tokens=next_tokens,
        elapsed_ms=elapsed_ms,
        device=model_device(model),
        truncated=truncated,
    )


def head_attention_summary(pattern: np.ndarray) -> dict[str, Any]:
    """Small human-readable statistics for one head's (queries, keys) attention table."""

    pattern = np.asarray(pattern)
    if pattern.ndim != 2 or pattern.shape[0] != pattern.shape[1]:
        raise ValueError("pattern must be a square (seq_len, seq_len) attention matrix.")
    length = pattern.shape[0]
    previous_token = float(np.diag(pattern, k=-1).mean()) if length > 1 else 0.0
    self_attention = float(np.diag(pattern).mean())
    last_row = pattern[-1]
    most_attended_key = int(last_row.argmax())
    return {
        "previous_token_attention": previous_token,
        "self_attention": self_attention,
        "last_query_most_attended_key": most_attended_key,
        "last_query_most_attended_weight": float(last_row[most_attended_key]),
    }


def find_candidate(layer: int, head: int) -> HeadScore | None:
    """Return the saved score record if (layer, head) is a top-5 candidate."""

    for candidate in TOP_INDUCTION_CANDIDATES:
        if candidate.layer == layer and candidate.head == head:
            return candidate
    return None
