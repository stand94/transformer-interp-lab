"""正式复现第 0 步：加载 GPT-2 Small，跑通第一次前向传播并抓取激活缓存。

运行（项目目录下）：
    .venv\\Scripts\\python.exe experiments\\00_load_gpt2_smoke.py

模型会下载到环境变量 HF_HOME 指定的缓存目录（本项目放在 D 盘 .cache 里）。
"""

import os
import sys
import time
from pathlib import Path

# Keep the Hugging Face cache inside this project on D: even when the script is
# launched from a normal PowerShell window without manually setting HF_HOME.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCAL_HF_HOME = PROJECT_ROOT / ".cache" / "huggingface"
os.environ.setdefault("HF_HOME", str(LOCAL_HF_HOME))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
if (LOCAL_HF_HOME / "hub" / "models--gpt2").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformer_lens import TransformerBridge

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

torch.set_printoptions(precision=4, sci_mode=False)

MODEL_NAME = "gpt2"  # GPT-2 Small: 12 层、12 个注意力头、768 维残差流
PROMPT = "The opposite of hot is"

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("HF cache:", os.environ.get("HF_HOME", "(default)"))
print("Loading GPT-2 Small. First run downloads weights; later runs use local cache...", flush=True)

started = time.time()
model = TransformerBridge.boot_transformers(
    MODEL_NAME,
    device="cuda" if torch.cuda.is_available() else "cpu",
    dtype=torch.float32,
)
model.eval()
print(f"Loaded in {time.time() - started:.1f}s")
print("Model type:", type(model).__name__)
print("Config summary:")
for field in ("n_layers", "n_heads", "d_model", "d_vocab", "n_ctx"):
    try:
        print(f"  {field} = {getattr(model.cfg, field)}")
    except Exception as exc:
        print(f"  {field}: unavailable ({exc})")

total_params = sum(p.numel() for p in model.parameters())
print(f"Total parameters: {total_params:,}")
print("Model dtype:", next(model.parameters()).dtype)
print("Model device:", next(model.parameters()).device)

# ---------------------------------------------------------------------------
# Tokenize: text -> integer token ids. GPT-2 uses a byte-level BPE tokenizer.
# ---------------------------------------------------------------------------
tokens = model.to_tokens(PROMPT)
print("\nPrompt:", PROMPT)
print("Tokens shape:", tuple(tokens.shape))
print("Token strings:", model.to_str_tokens(PROMPT))

# ---------------------------------------------------------------------------
# Forward pass + activation cache.
# run_with_cache returns (logits, cache): logits are next-token scores for
# every position, cache holds intermediate activations captured by hooks.
# ---------------------------------------------------------------------------
with torch.no_grad():
    logits, cache = model.run_with_cache(tokens)

print("\nLogits shape:", tuple(logits.shape), "(batch, position, vocabulary)")
# Raw logits are scores before softmax; their absolute values can all be
# negative. Only their differences matter after softmax.
last_logits_for_stats = logits[0, -1]
print(
    "Last-position raw logits: min=%.2f max=%.2f (negative absolute values are normal)"
    % (last_logits_for_stats.min().item(), last_logits_for_stats.max().item())
)
print("Number of cached activation entries:", len(cache.cache_dict))
print("\nSome cached activations (name -> shape):")
for i, (name, value) in enumerate(cache.cache_dict.items()):
    if i >= 18:
        break
    print(f"  {name}: {tuple(value.shape)}")

# Only the last position predicts the next token after the prompt.
last_logits = logits[0, -1, :]
top_values, top_indices = torch.topk(last_logits, k=5)
probabilities = torch.softmax(last_logits, dim=-1)
print("\nNext-token prediction after:", repr(PROMPT))
for rank in range(5):
    token_id = int(top_indices[rank])
    token_text = model.tokenizer.decode([token_id])
    print(
        f"  #{rank + 1}: token {token_text!r} id={token_id} "
        f"logit={top_values[rank].item():.4f} prob={probabilities[token_id].item():.4f}"
    )

print("\nPeak CUDA memory allocated: %.1f MB" % (torch.cuda.max_memory_allocated() / 1024**2 if torch.cuda.is_available() else 0.0))
print("Experiment 00 finished: GPT-2 Small loaded and activation cache captured.")
