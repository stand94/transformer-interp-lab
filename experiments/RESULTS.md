# Experiment log

记录在这台电脑（Lenovo ThinkBook 16 G5+ IRH，NVIDIA GeForce RTX 3050 Laptop GPU 4GB，Python 3.11.9，PyTorch 2.14.1+cu126，TransformerLens 4.5.0）上的真实运行结果。

## 2026-12-30 — Experiment 00: load GPT-2 Small and capture activations

Script: `experiments/00_load_gpt2_smoke.py`

Model:

- Repository: `gpt2` (GPT-2 Small), loaded with `TransformerBridge.boot_transformers("gpt2", device="cuda", dtype=torch.float32)`
- Layers: 12, attention heads: 12, hidden size: 768, vocabulary: 50,257, context: 1,024
- Device: `cuda:0`, dtype `float32`
- Model load time (cached): 1.2 s
- PyTorch parameter count: 145,701,120（包含权重存储中的 embedding / output 相关参数；GPT-2 Small 常说的 124M 指非 embedding 主体规模）

Input/output:

- Prompt: `The opposite of hot is`
- Tokens: `['<|endoftext|>', 'The', ' opposite', ' of', ' hot', ' is']`，shape `(1, 6)`
- Logits shape: `(1, 6, 50257)`
- Activation cache entries: `493`
- Example cached tensors: `blocks.0.hook_resid_pre` `(1, 6, 768)`, `blocks.0.attn.hook_q` `(1, 6, 12, 64)`
- Peak PyTorch CUDA memory allocated: `625.9 MB`

Next-token prediction at the final position:

| Rank | Token | ID | Logit | Probability |
|---:|---|---:|---:|---:|
| 1 | ` cold` | 4692 | -71.2685 | 0.0996 |
| 2 | ` the` | 262 | -71.5344 | 0.0764 |
| 3 | ` not` | 407 | -71.8406 | 0.0562 |
| 4 | ` a` | 257 | -71.8753 | 0.0543 |
| 5 | ` hot` | 3024 | -72.0538 | 0.0454 |

Note: GPT-2 Small is a base language model, not an instruction-tuned assistant; its next-token distribution can be spread across several plausible tokens. Raw logits are pre-softmax scores, so all-negative absolute values are fine — only relative differences matter.

## 2026-12-30 — Experiment 01: TransformerBridge vs native Hugging Face parity

Script: `experiments/01_bridge_hf_parity.py`

Purpose: before interpreting internals, verify that the bridge used for hooks preserves the model's numerical behaviour.

Setup: both models load the same local GPT-2 Small weights in float32 on CUDA; Hugging Face `GPT2LMHeadModel` uses `attn_implementation="eager"`; both receive exactly the same Hugging Face tokenizer `input_ids` with `torch.no_grad()`.

| Prompt | Max absolute logit difference | Hugging Face argmax | Bridge argmax |
|---|---:|---|---|
| `The sky is` | 4.58e-05 | ` the` | ` the` |
| `The opposite of hot is` | 6.48e-05 | ` cold` | ` cold` |
| `To be or not to be, that is the` | 6.10e-05 | ` question` | ` question` |

Overall maximum absolute difference: **6.48e-05** (tolerance 1e-3). PASS.

Conclusion: TransformerBridge raw-weight loading matches native Hugging Face within float32 tolerance, so activations captured by its hooks can be trusted for the next interpretability experiments.

## Reproduce these two experiments

`HF_HOME` should point to the project-local `.cache/huggingface` directory. First download needs network access; subsequent runs work with `HF_HUB_OFFLINE=1`.

```powershell
.\.venv\Scripts\python.exe .\experiments\00_load_gpt2_smoke.py
.\.venv\Scripts\python.exe .\experiments\01_bridge_hf_parity.py
```
