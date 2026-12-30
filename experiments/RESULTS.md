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

## 2026-12-30 — Experiment 02: finding induction-head candidates

Script: `experiments/02_find_induction_heads.py`

Method: GPT-2 Small was given 8 random sequences of 12 single-token English words, each sequence repeated twice (`w0..w11 w0..w11`, length 24, no BOS). For each layer/head, the **induction score** is the mean attention weight from second-copy query positions `w_i` (positions 12..22) to first-copy target positions `w_(i+1)` (positions 1..11). Previous-token score is the mean attention from each position to its immediate predecessor. Attention rows sum to 1.0 (verified min=max=1.0).

Layer-averaged scores:

| Layer | Mean induction score | Mean previous-token score |
|---:|---:|---:|
| 0 | 0.0300 | 0.0994 |
| 1 | 0.0302 | 0.1325 |
| 2 | 0.0089 | 0.2441 |
| 3 | 0.0052 | 0.2370 |
| 4 | 0.0064 | 0.1944 |
| 5 | 0.1839 | 0.1336 |
| 6 | 0.0863 | 0.1427 |
| 7 | 0.1695 | 0.1020 |
| 8 | 0.0638 | 0.0961 |
| 9 | 0.0994 | 0.0739 |
| 10 | 0.1576 | 0.0709 |
| 11 | 0.0834 | 0.0832 |

Top induction candidates (mean ± std across 8 sequences):

| Rank | Head | Induction score | Previous-token score |
|---:|---|---:|---:|
| 1 | L5.H5 | 0.8982 ± 0.0152 | 0.0464 |
| 2 | L6.H9 | 0.8439 ± 0.0370 | 0.0473 |
| 3 | L5.H1 | 0.8237 ± 0.0345 | 0.0445 |
| 4 | L7.H10 | 0.7891 ± 0.0467 | 0.0481 |
| 5 | L7.H2 | 0.6352 ± 0.0398 | 0.0486 |
| 6 | L10.H7 | 0.5091 ± 0.0454 | — |
| 7 | L10.H1 | 0.3277 ± 0.0472 | — |
| 8 | L9.H6 | 0.3066 ± 0.0230 | — |

The clearest previous-token head is **L4.H11** (previous-token score 0.9864, induction score 0.0). The induction pattern emerges sharply around layers 5–7; early layers do not show it. Raw per-sequence scores are saved locally in `outputs/02_induction_scores.pt` (ignored by Git).

Important: these are attention-pattern correlations, not yet proof of causal copying. Experiment 03 tests causality.

## 2026-12-30 — Experiment 03: zero ablation of induction-head candidates

Script: `experiments/03_ablate_induction_heads.py`

Method: on the same 8 repeated sequences, zero out the output `z` of selected attention head(s) before the output projection using `run_with_hooks` on `blocks.L.attn.hook_z`. Measure next-token cross-entropy/accuracy:

- **second copy**: logits at positions 11..22 predict tokens 12..23 (copying / induction condition).
- **rest**: positions 1..11 of second copy (exclude position 0 because predicting `w0` after the last token of the first copy has no earlier repetition cue).
- **first copy**: logits at positions 0..10 predict tokens 1..11 (control; random sequence has not repeated yet, so accuracy should be near 0 and should not depend on induction heads).

| Condition | 2nd-copy loss | 2nd-copy acc | Rest loss (w1..w11) | Rest acc | 1st-copy loss | 1st-copy acc |
|---|---:|---:|---:|---:|---:|---:|
| baseline (no ablation) | 1.3569 | 0.865 | 0.8557 | 0.943 | 9.1593 | 0.000 |
| single L5.H5 | 1.8626 | 0.802 | 1.4171 | 0.875 | 9.0337 | 0.000 |
| single L6.H9 | 1.4780 | 0.833 | 0.9938 | 0.909 | 9.0953 | 0.000 |
| single L5.H1 | 1.4990 | 0.885 | 1.0032 | 0.966 | 9.0987 | 0.000 |
| single L7.H10 | 1.3017 | 0.865 | 0.7931 | 0.943 | 9.1409 | 0.000 |
| single L7.H2 | 1.4169 | 0.854 | 0.9195 | 0.932 | 9.1682 | 0.000 |
| control single L2.H0 (low induction) | 1.5597 | 0.823 | 1.0698 | 0.898 | 9.2263 | 0.000 |
| control single L5.H7 (same-layer low induction) | 1.3773 | 0.865 | 0.8747 | 0.943 | 9.2153 | 0.000 |
| control single L6.H11 (same-layer low induction) | 1.2987 | 0.875 | 0.7926 | 0.955 | 9.1759 | 0.000 |
| control single L7.H4 (same-layer low induction) | 1.3607 | 0.854 | 0.8574 | 0.932 | 9.1685 | 0.000 |
| top2: L5.H5 + L6.H9 | 2.1064 | 0.802 | 1.6813 | 0.875 | 8.9994 | 0.000 |
| top3: + L5.H1 | 2.1172 | 0.708 | 1.6623 | 0.773 | 9.2514 | 0.000 |
| top4: + L7.H10 | 2.2568 | 0.635 | 1.7982 | 0.693 | 9.4248 | 0.000 |
| top5: all five | **3.5106** | **0.292** | **3.1579** | **0.318** | 9.4793 | 0.000 |
| control trio: L5.H7 + L6.H11 + L7.H4 | 1.3144 | 0.865 | 0.8043 | 0.943 | 9.2419 | 0.000 |

Per-position top-1 accuracy on second copy (averaged over 8 sequences):

```text
position:   w0   w1   w2   w3   w4   w5   w6   w7   w8   w9   w10  w11
baseline:   0.00 0.50 0.88 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00
top5 abl:   0.00 0.38 0.12 0.25 0.12 0.12 0.25 0.38 0.38 0.62 0.38 0.50
```

Interpretation (cautious):

- Removing the five high-induction-score heads together causes a large, selective collapse of copying on the repeated segment: rest accuracy 94.3% → 31.8%, rest cross-entropy 0.856 → 3.158. The first copy (no prior occurrence to copy from) remains at chance accuracy and its loss changes little, so this is not a generic model break.
- A size-matched trio of low-induction control heads from the same layers (L5.H7 + L6.H11 + L7.H4) leaves rest accuracy unchanged at 94.3% and slightly lowers loss. Single same-layer controls have small/no effect. One low-induction head L2.H0 does hurt a bit when ablated, reminding us that low induction score does not prove a head is unimportant.
- Individual ablations show partial redundancy: L5.H5 has the largest single-head loss increase (rest loss 0.856 → 1.417), L6.H9 and L5.H1 also increase loss, L7.H2 smaller, while L7.H10 alone does not hurt. Accuracy and loss can disagree for a single head (for L5.H1, rest loss rises 0.856 → 1.003 while top-1 accuracy rises slightly from 0.943 → 0.966), so we rely primarily on cross-entropy over multiple sequences and report both. A plausible interpretation is redundancy: other induction heads can still get many top-1 predictions right when one head is missing, while the full joint ablation removes the backup pathways as well. This is a hypothesis for further tests, not yet established.
- Raw per-sequence records are in `outputs/03_ablation_results.json` (ignored by Git).

Next: activation patching / finer causal tests and robustness checks across more sequences and seeds.
