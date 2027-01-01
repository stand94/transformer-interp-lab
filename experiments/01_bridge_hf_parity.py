"""复现可信度检查：TransformerBridge 的 logits 是否与原生 Hugging Face 一致。

目的：做可解释性之前先确认模型加载没有改变数值。
方法：让原生 AutoModelForCausalLM（eager attention，float32）与
TransformerBridge.boot_transformers 读取同一份 GPT-2 Small 权重、同一组 input_ids，
比较最后位置 logits 的最大绝对误差。

本地已缓存模型时可离线运行（设置 HF_HUB_OFFLINE=1）。
"""

import os
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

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
from transformers import AutoModelForCausalLM, AutoTokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"
prompts = [
    "The sky is",
    "The opposite of hot is",
    "To be or not to be, that is the",
]

tokenizer = AutoTokenizer.from_pretrained("gpt2")
hf_model = AutoModelForCausalLM.from_pretrained("gpt2", attn_implementation="eager").to(device).eval()
bridge = TransformerBridge.boot_transformers("gpt2", device=device, dtype=torch.float32)
bridge.eval()

print("device:", device, "| HF class:", type(hf_model).__name__, "| bridge:", type(bridge).__name__)
max_error = 0.0
with torch.no_grad():
    for prompt in prompts:
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        hf_logits = hf_model(ids).logits
        bridge_logits = bridge(ids)
        if isinstance(bridge_logits, tuple):
            bridge_logits = bridge_logits[0]
        error = (hf_logits - bridge_logits).abs().max().item()
        max_error = max(max_error, error)
        hf_top = tokenizer.decode([int(hf_logits[0, -1].argmax())])
        bridge_top = tokenizer.decode([int(bridge_logits[0, -1].argmax())])
        print(f"  {prompt!r}: max_abs_diff={error:.2e} | HF top={hf_top!r} | bridge top={bridge_top!r}")

print(f"Overall maximum absolute logit difference: {max_error:.2e}")
assert max_error < 1e-3, "Bridge logits differ from native Hugging Face beyond tolerance"
print("PASS: TransformerBridge raw weights match native Hugging Face within float32 tolerance.")
