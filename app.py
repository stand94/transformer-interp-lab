r"""Interactive Streamlit app for exploring GPT-2 Small attention heads.

Run locally from the project root:
    .\.venv\Scripts\streamlit.exe run app.py

The app is a visualization layer over interp_lab.analysis. It loads GPT-2 Small
from the project-local cache, runs one forward pass per submitted prompt, and
lets the visitor inspect the 12 × 12 causal attention tables and next-token
probability distribution. The benchmark evidence tab reads saved figures and
numbers from Experiments 01–03.
"""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_ROOT / ".cache"
os.environ.setdefault("HF_HOME", str(CACHE_DIR / "huggingface"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
(CACHE_DIR / "matplotlib").mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch

from interp_lab import (
    NUM_HEADS,
    NUM_LAYERS,
    PREVIOUS_TOKEN_HEAD,
    TOP_INDUCTION_CANDIDATES,
    HeadScore,
    NextToken,
    PromptAnalysis,
    analyze_prompt,
    find_candidate,
    head_attention_summary,
    load_model,
)

DEFAULT_PROMPT = "The opposite of hot is"
MAX_TOKENS = 48
FIG_DIR = PROJECT_ROOT / "docs" / "figures"


st.set_page_config(
    page_title="GPT-2 Attention Explorer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()


@st.cache_data(show_spinner=False, max_entries=24)
def get_analysis(prompt: str, max_tokens: int = MAX_TOKENS) -> PromptAnalysis:
    return analyze_prompt(get_model(), prompt, max_tokens=max_tokens)


def select_head(layer: int, head: int) -> None:
    st.session_state["layer_idx"] = layer
    st.session_state["head_idx"] = head


def pretty_token(token: str) -> str:
    if token == " ":
        return "·"
    if token.startswith(" ") and len(token) > 1:
        return "·" + token[1:]
    return token


def plot_attention(pattern: np.ndarray, labels: list[str], layer: int, head: int, candidate: HeadScore | None) -> plt.Figure:
    n = len(labels)
    vmax = float(pattern.max())
    size = max(7.2, min(11.2, 5.6 + 0.105 * n))
    fig, ax = plt.subplots(figsize=(size, size * 0.86), dpi=150)
    image = ax.imshow(pattern, cmap="magma", vmin=0.0, vmax=max(vmax, 0.05), interpolation="nearest", aspect="equal")
    ax.set_title(f"Layer {layer} · Head {head} — causal attention weights", fontsize=13, fontweight="bold", pad=13, color="#13293D")
    ax.set_xlabel("Key position (token being attended to)", fontsize=10.5, color="#334155", labelpad=9)
    ax.set_ylabel("Query position (token doing the attending)", fontsize=10.5, color="#334155", labelpad=9)

    step = 1 if n <= 26 else (2 if n <= 38 else 3)
    ticks = list(range(0, n, step))
    tick_labels = [f"{i}:{pretty_token(labels[i])}" for i in ticks]
    font_size = 8.3 if n <= 12 else (7.3 if n <= 24 else 6.2)
    ax.set_xticks(ticks, tick_labels, rotation=48, ha="right", fontsize=font_size, color="#263238")
    ax.set_yticks(ticks, tick_labels, fontsize=font_size, color="#263238")

    if n <= 10:
        for i in range(n):
            for j in range(n):
                value = float(pattern[i, j])
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7.5,
                        color="#0B1020" if value > 0.55 * max(vmax, 0.05) else "#F8FAFC")
    if candidate is not None:
        ax.text(0.995, -0.18, "★ top-5 induction candidate", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=8.2, color="#B42318", fontweight="bold")

    colorbar = fig.colorbar(image, ax=ax, fraction=0.042, pad=0.035, shrink=0.86)
    colorbar.set_label("Attention weight", fontsize=9.5)
    colorbar.ax.tick_params(labelsize=8.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig


def render_prediction_rows(items: list[NextToken]) -> None:
    rows = []
    for rank, item in enumerate(items, start=1):
        shown = html.escape(item.token.replace(" ", "·"))
        width = max(1.2, item.probability * 100)
        rows.append(
            f'<div class="pred-row"><span class="pred-rank">{rank}</span>'
            f'<span class="pred-token">{shown}</span>'
            f'<span class="pred-track"><span class="pred-fill" style="width:{width:.2f}%"></span></span>'
            f'<span class="pred-value">{item.probability * 100:.2f}%</span></div>'
        )
    st.markdown('<div class="pred-box">' + "".join(rows) + "</div>", unsafe_allow_html=True)


st.markdown(
    """
    <style>
    .block-container { padding-top: 1.25rem; padding-bottom: 2.4rem; max-width: 1320px; }
    .hero {
        background: linear-gradient(135deg, #0B2545 0%, #1B4F72 55%, #2F6085 100%);
        border-radius: 20px; padding: 26px 32px 24px 32px; color: white;
        box-shadow: 0 10px 30px rgba(11,37,69,.16); margin-bottom: 14px;
    }
    .hero .eyebrow { font-size: 11px; letter-spacing: 1.6px; text-transform: uppercase; opacity: .78; font-weight: 700; }
    .hero h1 { margin: 6px 0 5px 0; font-size: 34px; font-weight: 760; color: white; letter-spacing: -.3px; }
    .hero p { margin: 0; max-width: 860px; opacity: .92; font-size: 15.2px; line-height: 1.55; color: #EDF5FC; }
    .token-row { display:flex; flex-wrap:wrap; gap:8px; margin: 4px 0 10px 0; }
    .token-pill {
        display:inline-flex; align-items:center; gap:7px; background:#F3F7FB; border:1px solid #D7E3EF;
        border-radius: 9px; padding: 5px 10px 5px 6px; font-size: 13px; color:#1F2937;
    }
    .token-pill .idx { background:#1F4E79; color:white; border-radius:6px; padding:1px 6px; font-size:11px; font-weight:700; }
    .token-pill .tok { font-family: "Consolas", "Courier New", monospace; white-space: pre; font-size:13px; }
    .verdict { border-radius: 12px; padding: 11px 14px; font-size: 13.5px; line-height: 1.45; margin: 5px 0 10px 0; }
    .verdict.good { background:#ECFDF3; border:1px solid #ABEFC6; color:#085D3A; }
    .verdict.info { background:#EFF8FF; border:1px solid #B2DDFF; color:#175CD3; }
    .verdict.neutral { background:#F8FAFC; border:1px solid #E2E8F0; color:#475569; }
    div[data-testid="stMetric"] { background:#F8FBFD; border:1px solid #DDE8F1; padding:12px 15px; border-radius:13px; }
    div[data-testid="stMetric"] label { color:#52667A !important; }
    .pred-box { background:#FFFFFF; border:1px solid #E1E9F1; border-radius:13px; padding:6px 14px; }
    .pred-row { display:grid; grid-template-columns: 24px minmax(90px, 1.1fr) minmax(120px, 3fr) 64px; gap:9px; align-items:center; padding:7px 0; }
    .pred-rank { color:#8093A6; font-size:12px; font-weight:700; }
    .pred-token { font-family:"Consolas","Courier New",monospace; font-weight:700; color:#16324F; white-space:pre; }
    .pred-track { height:9px; background:#EDF2F7; border-radius:99px; overflow:hidden; }
    .pred-fill { display:block; height:100%; background:linear-gradient(90deg,#2F6085,#39A0A0); border-radius:99px; }
    .pred-value { text-align:right; font-variant-numeric:tabular-nums; color:#34495E; font-weight:650; font-size:13px; }
    .small-note { color:#64748B; font-size:12.5px; line-height:1.55; }
    div[data-testid="stSidebar"] { background:#F5F8FB; }
    .stButton > button { border-radius: 10px; font-weight: 600; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { border-radius: 10px 10px 0 0; padding: 8px 16px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Mechanistic Interpretability · GPT-2 Small · Interactive Demo</div>
      <h1>GPT-2 Attention Explorer</h1>
      <p>Enter a prompt, then open the model's 12 layers × 12 attention heads. Each heatmap is a causal attention table:
      <b>rows are queries, columns are keys</b>. Explore how tokens read earlier context and which heads were flagged as
      <b>induction-head candidates</b> in our reproducible experiment.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

for key, value in {"layer_idx": 5, "head_idx": 5, "prompt_text": DEFAULT_PROMPT, "active_prompt": DEFAULT_PROMPT}.items():
    if key not in st.session_state:
        st.session_state[key] = value

with st.sidebar:
    st.markdown("## 🔍 Explore a prompt")
    with st.form("prompt_form", border=False):
        st.text_area(
            "Prompt (English works best for GPT-2)",
            key="prompt_text",
            height=105,
            max_chars=300,
            help="GPT-2 is an English base language model. Prompts longer than 48 tokens (including BOS) are truncated in this demo.",
        )
        submitted = st.form_submit_button("Analyze attention", type="primary", width="stretch")
    st.caption("Try a factual prompt, a repeated phrase, or a sentence with pronouns. Compare different heads to see different reading strategies.")

    st.divider()
    st.markdown("### Quick presets")
    st.caption("Saved findings from Experiment 02 on repeated random sequences:")
    presets = [
        ("★ L5.H5 · top induction", 5, 5),
        ("L6.H9 · induction candidate", 6, 9),
        ("L5.H1 · induction candidate", 5, 1),
        ("L4.H11 · previous-token head", 4, 11),
    ]
    for label, layer, head in presets:
        st.button(label, key=f"preset_{layer}_{head}", on_click=select_head, args=(layer, head), width="stretch")
    st.divider()
    st.markdown("### Benchmark evidence")
    st.caption("Baseline accuracy **94.3% → 31.8%** after ablating the five induction-head candidates together.")
    st.markdown("[Source, experiments & limitations](https://github.com/stand94/transformer-interp-lab)")

if submitted:
    cleaned = st.session_state["prompt_text"].strip()
    if cleaned:
        st.session_state["active_prompt"] = cleaned
    else:
        st.error("Enter a non-empty prompt first.")

try:
    analysis = get_analysis(st.session_state["active_prompt"], MAX_TOKENS)
except Exception as exc:  # user-facing diagnostic for missing weights / GPU problems
    st.error(f"Could not load GPT-2 Small or run the forward pass: {exc}")
    st.info("Run `.\\scripts\\reproduce_all.py` once with network access to download the model into `.cache/huggingface/`.")
    st.stop()

device_label = torch.cuda.get_device_name(0) if torch.cuda.is_available() and analysis.device.startswith("cuda") else analysis.device

tab_live, tab_evidence, tab_about = st.tabs(["🔬 Live attention explorer", "📊 Benchmark evidence", "🧭 How to read / limits"])

with tab_live:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tokens processed", f"{analysis.seq_len}", "including <bos>")
    m2.metric("Layers × heads", f"{NUM_LAYERS} × {NUM_HEADS}", "144 attention tables")
    m3.metric("Forward pass", f"{analysis.elapsed_ms:.1f} ms", "one GPT-2 Small pass")
    m4.metric("Model device", "CUDA" if analysis.device.startswith("cuda") else "CPU", device_label[:30])

    if analysis.truncated:
        st.warning(f"Prompt exceeded {MAX_TOKENS} tokens and was truncated to the first {MAX_TOKENS} tokens (including BOS).")

    st.markdown("#### Tokenization")
    pills = "".join(
        f'<span class="token-pill"><span class="idx">{i}</span><span class="tok">{html.escape(pretty_token(tok))}</span></span>'
        for i, tok in enumerate(analysis.tokens)
    )
    st.markdown(f'<div class="token-row">{pills}</div>', unsafe_allow_html=True)
    st.caption("Token 0 is GPT-2's beginning-of-sequence marker. The remaining pills are the pieces produced by GPT-2's byte-level BPE tokenizer.")

    left, right = st.columns([1.0, 2.45], gap="large")
    with left:
        st.markdown("#### Choose a head")
        layer = st.selectbox("Layer", options=list(range(NUM_LAYERS)), key="layer_idx", format_func=lambda i: f"L{i} · Layer {i + 1}")
        head = st.selectbox("Head", options=list(range(NUM_HEADS)), key="head_idx", format_func=lambda h: f"H{h} · Head {h + 1}")

        candidate = find_candidate(layer, head)
        if candidate is not None:
            st.markdown(
                f'<div class="verdict good"><b>★ Top-5 induction candidate</b><br>Mean induction score '
                f'<b>{candidate.mean_induction_score:.4f} ± {candidate.std_induction_score:.4f}</b> on 8 repeated random sequences.</div>',
                unsafe_allow_html=True,
            )
        elif layer == PREVIOUS_TOKEN_HEAD.layer and head == PREVIOUS_TOKEN_HEAD.head:
            st.markdown(
                '<div class="verdict info"><b>Previous-token head · mechanism contrast</b><br>'
                'High previous-token attention (<b>0.986</b> on repeated probes), induction score 0. It mainly looks one step back.</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="verdict neutral"><b>Exploratory head</b><br>Not in the saved top-5 induction ranking. '
                'It may serve another function; inspect its pattern on this prompt.</div>',
                unsafe_allow_html=True,
            )

        pattern = analysis.patterns[layer, head]
        summary = head_attention_summary(pattern)
        st.markdown("#### This head on this prompt")
        st.metric("Attention to previous token", f"{summary['previous_token_attention'] * 100:.1f}%", help="Mean of the first sub-diagonal: query i attends to key i−1.")
        st.metric("Attention to self", f"{summary['self_attention'] * 100:.1f}%", help="Mean of the main diagonal: query i attends to key i.")
        st.caption(
            f"At the final token, this head puts most of its attention on key "
            f"**{summary['last_query_most_attended_key']} (`{pretty_token(analysis.tokens[summary['last_query_most_attended_key']])}`)**: "
            f"**{summary['last_query_most_attended_weight'] * 100:.1f}%**."
        )
        st.info("Induction scores are benchmark averages from the repeated-sequence experiment. **The heatmap and readouts here are computed live for your prompt.**")

    with right:
        fig = plot_attention(pattern, analysis.tokens, layer, head, candidate)
        st.pyplot(fig, clear_figure=True, width="stretch")
        plt.close(fig)
        st.markdown(
            '<div class="small-note">Each row sums to 1. The upper-right region is masked to zero because a token cannot attend to future tokens. '
            'Bright cells mean that the query token reads that key token strongly.</div>',
            unsafe_allow_html=True,
        )

    st.divider()
    pred_col, note_col = st.columns([1.45, 1.0], gap="large")
    with pred_col:
        st.markdown("#### What does the model predict next?")
        st.caption(f"GPT-2's next-token distribution after “{analysis.prompt}” (final position, top-5 probabilities).")
        render_prediction_rows(analysis.next_tokens)
    with note_col:
        st.markdown("#### Reading these predictions")
        st.write(
            "GPT-2 Small is a **base** language model, not an instruction-tuned assistant. Its probability mass is often spread over "
            "several plausible next tokens, and small prompts can change the ranking. The attention view shows *where* each head reads; "
            "it does not by itself prove that the head causes the prediction."
        )
        st.caption("Try comparing L5.H5 with L4.H11, or explore a head that is not in the candidate list.")

with tab_evidence:
    st.markdown("### Reproducible benchmark results")
    st.markdown("These figures are generated by the repository's own experiments and saved under `docs/figures/`. They are **not** computed from your prompt above.")
    st.markdown("#### 1 · Where are induction scores high?")
    st.image(str(FIG_DIR / "fig1_induction_score_heatmap.png"), caption="Experiment 02: mean attention from second-copy w_i to first-copy w_(i+1), averaged over 8 random repeated sequences.", width="stretch")
    table = pd.DataFrame([
        {"rank": i + 1, "head": f"L{c.layer}.H{c.head}", "mean induction score": round(c.mean_induction_score, 4), "std": round(c.std_induction_score, 4)}
        for i, c in enumerate(TOP_INDUCTION_CANDIDATES)
    ])
    st.dataframe(table, hide_index=True, width="stretch")
    st.markdown("#### 2 · What happens when we remove them?")
    st.image(str(FIG_DIR / "fig2_ablation_summary.png"), caption="Experiment 03: zero ablation of the candidate heads selectively breaks repeated-copy accuracy and raises cross-entropy.", width="stretch")
    st.markdown("#### 3 · What does the raw attention look like?")
    st.image(str(FIG_DIR / "fig3_attention_patterns.png"), caption="Actual 24×24 attention patterns on a deterministic repeated sequence. Green box: induction-copying region in second half.", width="stretch")
    st.info("Controls: same-layer low-induction trio stays at 94.3% accuracy; first-copy accuracy remains at chance (0%). Joint ablation is strong causal evidence but does not prove exclusivity.")

with tab_about:
    c1, c2 = st.columns([1.15, 1.0], gap="large")
    with c1:
        st.markdown("### How to read the heatmap")
        st.markdown(
            """
            - **Rows = queries, columns = keys.** Cell `(i, j)` answers: *when token `i` is asking, how much attention weight does it give token `j`?*
            - **Causal mask:** token `i` may only attend to `j ≤ i`; entries above the diagonal are zero. Each row sums to 1.
            - **Induction head:** when `w_i` appears again, it tends to look at the first-copy token `w_(i+1)` right after the previous occurrence, helping predict what comes next.
            - **Previous-token head:** mostly reads the immediately preceding token (sub-diagonal), a useful control pattern.
            - **Hook:** PyTorch forward hooks capture each layer's attention pattern during a normal forward pass without changing the model's computation.
            - **Zero ablation:** replace a selected head's output `z` with zeros before its output projection. If repeated-copy performance collapses, the head has a causal contribution.
            """
        )
        st.markdown("### Why is 94.3% not a general accuracy benchmark?")
        st.write(
            "It is top-1 accuracy on the second copy's positions w1..w11 for random repeated sequences. With induction heads intact, GPT-2 copies "
            "the previously seen successor; it is a controlled diagnostic, not a claim of 94% performance on general language tasks."
        )
    with c2:
        st.markdown("### Contribution, attribution & limits")
        st.markdown(
            """
            **Built for this project:** original PyTorch/TransformerLens experiment scripts, figures, unit tests and this Streamlit interface.

            **Tooling:** OpenAI GPT-2 Small via Hugging Face Transformers + TransformerLens 4.5 (`TransformerBridge`). Research background: induction heads / mechanistic interpretability literature (e.g. Olsson et al., 2022).

            **Development transparency:** learning/portfolio project by `stand94`, built with AI coding assistance (DeepSeek Harness). Results were executed and verified locally.

            **Limits:** one small open-weight model; synthetic repeated sequences; 8 fixed-seed probes; attention is correlational. Joint ablation supports selective causal contribution but not exclusivity or generalization to frontier models.

            [GitHub repository](https://github.com/stand94/transformer-interp-lab) · MIT-licensed original code
            """
        )
