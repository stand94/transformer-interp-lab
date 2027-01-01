# Transformer Interpretability Lab

**A reproducible mechanistic-interpretability reproduction on GPT-2 Small: locating induction-head candidates and testing them with zero ablation.**

English | [简体中文](README.zh-CN.md)

[![Python](https://img.shields.io/badge/Python-3.11.9-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14.1%2Bcu126-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![TransformerLens](https://img.shields.io/badge/TransformerLens-4.5.0-4B8BBE)](https://github.com/TransformerLensOrg/TransformerLens)
[![License: MIT](https://img.shields.io/badge/License-MIT-2E8B57.svg)](LICENSE)

> **Project status:** early-stage, learning-oriented reproduction with a complete first experiment loop: numerical baseline → observational head screening → causal ablation → saved results and figures. It is **not** a novel research claim or a SOTA result.

## Why this project

GPT-2 Small is a good organism for mechanistic interpretability: it is an open-weight, decoder-only Transformer with 12 layers and 12 attention heads, small enough to inspect on a 4 GB laptop GPU. This project asks a concrete question:

> **Which attention heads learn to use repeated context to copy the token that followed the previous occurrence?**

That behaviour is associated with **induction heads**: when `w_i` appears again, the head attends to the first-copy token `w_(i+1)` immediately after the previous `w_i`, making it easier to predict `w_(i+1)` next.

We do not train GPT-2. We load the pretrained weights, capture internal activations with PyTorch hooks, and then intervene on them.

## Key results

| Check | Result |
|---|---|
| Loading & activation capture | `TransformerBridge.boot_transformers("gpt2")` on CUDA; **493** cached activation tensors for a 6-token prompt; **625.9 MB** peak allocated CUDA memory |
| Numerical parity with Hugging Face | Same `input_ids`, float32 eager attention on 3 prompts → max absolute logit difference **6.48e-05** |
| Induction-head candidates | Top five of 12×12 heads: **L5.H5 (0.898)**, **L6.H9 (0.844)**, **L5.H1 (0.824)**, **L7.H10 (0.789)**, **L7.H2 (0.635)** |
| Causal zero ablation | Removing all five together drops repeated-copy rest-position accuracy **94.3% → 31.8%** and raises cross-entropy **0.856 → 3.158** |
| Controls | Same-layer low-induction trio: **94.3% → 94.3%** accuracy (loss 0.856 → 0.804), first-copy accuracy stays at chance (0%) |

All numbers above are real local measurements. Full tables and caveats are in [`experiments/RESULTS.md`](experiments/RESULTS.md).

## Figures

### 1. Induction scores across all layers and heads

![Induction score heatmap for GPT-2 Small](docs/figures/fig1_induction_score_heatmap.png)

Mean attention weight from second-copy `w_i` to first-copy `w_(i+1)`, averaged over 8 random repeated sequences. The induction pattern is concentrated around layers 5–7 and is almost absent in the earliest layers. Stars mark the five candidates used for ablation.

### 2. Zero ablation selectively impairs copying

![Ablation accuracy and cross-entropy bar charts](docs/figures/fig2_ablation_summary.png)

Metrics are measured on the second-copy rest positions `w1..w11` (the `w0` wraparound position has no earlier repetition cue). Ablating a single head gives partial/mixed effects, consistent with redundancy; ablating the five candidates together produces a large selective collapse. A size-matched trio of low-induction heads from the same layers has essentially no effect. We report both top-1 accuracy and cross-entropy because they can disagree for individual heads.

### 3. What the attention actually looks like

![Attention patterns for a previous-token head and two induction candidates](docs/figures/fig3_attention_patterns.png)

Actual 24×24 causal attention tables on one deterministic repeated sequence (`garden light table ... | garden light table ...`). **L4.H11** is a classic previous-token head (bright sub-diagonal). **L5.H5** and **L6.H9** show the induction signature: in the second copy, queries attend to the first-copy successor inside the green box.

## Experiments

| Script | What it does | Saved evidence |
|---|---|---|
| [`experiments/00_load_gpt2_smoke.py`](experiments/00_load_gpt2_smoke.py) | Loads GPT-2 Small, tokenizes a prompt, runs forward, captures activation cache, prints top-5 next-token predictions | console log in [`RESULTS.md`](experiments/RESULTS.md) |
| [`experiments/01_bridge_hf_parity.py`](experiments/01_bridge_hf_parity.py) | Compares TransformerBridge logits with native Hugging Face `GPT2LMHeadModel` on identical `input_ids` | max absolute diff `6.48e-05` (PASS) |
| [`experiments/02_find_induction_heads.py`](experiments/02_find_induction_heads.py) | Builds 8 random repeated sequences; measures induction score and previous-token score for every layer/head | `outputs/02_induction_scores.pt` (generated locally, Git-ignored) |
| [`experiments/03_ablate_induction_heads.py`](experiments/03_ablate_induction_heads.py) | Zeroes selected head outputs `z`; compares baseline, single heads, cumulative top-k, and control heads | `outputs/03_ablation_results.json` (generated locally, Git-ignored) |
| [`experiments/04_make_figures.py`](experiments/04_make_figures.py) | Reproduces the three figures from saved data and one model forward pass | files under [`docs/figures/`](docs/figures) |

`lessons/` contains beginner-friendly runnable scripts on tensors, Softmax, autograd, training a tiny linear network, and PyTorch forward hooks. They are original teaching material for this repository, not third-party copied code.

## Interactive web app

`app.py` is an interactive **Streamlit** companion built on the same reproducible backend (`interp_lab/`):

- enter your own English prompt (up to 48 tokens including BOS in the demo);
- select any of the 12 layers × 12 attention heads, or use quick presets for **L5.H5**, **L6.H9**, **L5.H1**, and the previous-token control **L4.H11**;
- inspect a live causal attention heatmap with token labels, previous-token attention, self-attention, and the final query's strongest key;
- compare live predictions with the saved benchmark figures for candidate screening and zero ablation.

```powershell
# From the project root (model weights should already be cached)
.\.venv\Scripts\streamlit.exe run app.py
# Open the printed URL, normally http://localhost:8501
```

The backend has no Streamlit dependency and is covered by standard-library `unittest`. The UI itself is exercised headlessly through `streamlit.testing.v1.AppTest`.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Expected: **9 tests pass** (6 backend tests + 3 Streamlit interaction tests). The live app is a visualization of pretrained GPT-2 Small; it is not a fine-tuned model or a hosted online service.

## Quick start

Tested with **Windows 11, Python 3.11.9, PyTorch 2.14.1+cu126, TransformerLens 4.5.0, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB)**.

```powershell
# 1. From the project root: create an isolated environment with Python 3.11
py -3.11 -m venv .venv

# 2. Install dependencies (the requirements file includes the PyTorch CUDA 12.6 index)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 3. Run every experiment in order
.\.venv\Scripts\python.exe .\scripts\reproduce_all.py
```

- The scripts set `HF_HOME` to the project-local `.cache/huggingface` by default, so model weights stay on this drive. First run downloads GPT-2 Small (~550 MB); later runs use the local cache and work offline.
- Expected generated artifacts: `outputs/02_induction_scores.pt`, `outputs/03_ablation_results.json`, and the three PNGs under `docs/figures/`. `outputs/` and `.cache/` are Git-ignored.
- If GPT-2 Small is already cached elsewhere, set `HF_HOME` to that cache before running.

## Repository layout

```text
.
├── experiments/       # 00 smoke → 01 parity → 02 head screening → 03 ablation → 04 figures
├── lessons/           # original PyTorch foundations with runnable examples
├── interp_lab/        # reusable model-loading and attention-analysis backend (no Streamlit dependency)
├── app.py             # interactive Streamlit attention explorer
├── tests/             # unittest coverage for backend + headless Streamlit interactions
├── .streamlit/        # app theme and telemetry-off config
├── docs/figures/      # tracked result figures used in this README
├── docs/STUDY_GUIDE.md # Chinese self-study guide, oral pitch and interview questions
├── outputs/           # raw locally generated measurements (Git-ignored)
├── scripts/           # one-command PowerShell reproduction
├── requirements.txt
└── LICENSE            # MIT for this repository's own code and figures
```

## Interpretation and limitations

- **Attention scores are correlational.** High induction score motivates a causal test; it is not by itself proof of mechanism.
- **Joint ablation is strong causal evidence, not proof of exclusivity.** L5.H5 has the largest single-head effect, while other heads show partial redundancy. One low-induction head (L2.H0) also hurt when ablated, so low induction score does not mean "unimportant".
- **Metrics can diverge.** For example, ablating L5.H1 alone increased rest-position cross-entropy while slightly increasing top-1 accuracy; that is why both metrics and per-position results are recorded.
- **Small, controlled setting.** Results cover one model (GPT-2 Small), 8 synthetic sequences of 12 repeated single-token words, and a fixed seed family. They should not be generalized to frontier models or all language without further testing.
- Planned follow-ups: more random seeds and realistic text, activation patching, cross-model validation, and an interactive visualization app.

## Background, attribution & AI assistance

- Model: OpenAI **GPT-2** (Radford et al., 2019), loaded via Hugging Face Transformers.
- Tooling: **TransformerLens 4.5.0** (`TransformerBridge` API).
- Scientific background: induction heads and in-context learning, e.g. Olsson et al., *In-context Learning and Induction Heads* (2022), and the mechanistic-interpretability line of work from which this reproduction question comes.
- **All scripts, measurements, figures and lessons in this repository were created for this learning project.** The attention patterns and metrics are produced by our own code; no third-party code is vendored. Third-party libraries keep their own licenses.
- **Development transparency:** this is a learning/portfolio reproduction built by `stand94` with AI coding assistance (DeepSeek Harness). Model outputs, metrics, and scripts were executed and checked locally; the repository distinguishes reproduction from novel research and does not claim independent original discovery.

## License

The repository's own code and figures are released under the [MIT License](LICENSE). GPT-2 weights and third-party packages remain subject to their respective terms.
