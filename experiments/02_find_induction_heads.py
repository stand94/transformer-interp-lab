"""实验 02：用重复 token 序列寻找归纳头（induction heads）候选。

思路（来自 induction heads 的可解释性研究）：
给模型看一段随机序列，再把同一段重复一次：
    [w0, w1, ..., w(k-1), w0, w1, ..., w(k-1)]
当第二个 w_i 出现时，一个“归纳头”会把注意力放到第一次 w_i 后面那个 token
（也就是第一段的 w_(i+1)），这样就能学会“在当前上下文里，wi 后面接着谁”。

本脚本只做观察性测量：对每个注意力头，计算它在重复序列第二段的
queries 上，把多少注意力权重分给了“前一次出现之后”的位置。
高得分只是候选，是否真正造成复制行为还需要后续因果实验（消融/修补）。
"""

import os
import sys
from pathlib import Path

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

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_SEQUENCES = 8
SEED_BASE = 1234
HALF_LEN = 12
NUM_LAYERS = 12
NUM_HEADS = 12

# 找一批能编码为“单个 token”的常见英文单词，方便把序列读出来。
WORD_POOL = [
    " apple", " river", " cloud", " stone", " happy", " green", " chair", " music",
    " table", " light", " dream", " train", " bread", " queen", " silver", " garden",
    " orange", " window", " planet", " bottle", " market", " forest", " summer", " winter",
    " coffee", " bridge", " doctor", " golden", " yellow", " mountain", " morning", " evening",
]

print("Loading GPT-2 Small...", flush=True)
model = TransformerBridge.boot_transformers("gpt2", device=DEVICE, dtype=torch.float32)
model.eval()
tokenizer = model.tokenizer

single_token_words = []
for word in WORD_POOL:
    ids = tokenizer.encode(word, add_special_tokens=False)
    if len(ids) == 1:
        single_token_words.append((word.strip(), ids[0]))
print(f"Single-token word pool: {len(single_token_words)} words")
print("Example encodings:", single_token_words[:8])

all_scores = torch.empty(NUM_SEQUENCES, NUM_LAYERS, NUM_HEADS)
prev_token_scores = torch.empty(NUM_SEQUENCES, NUM_LAYERS, NUM_HEADS)
printed_example = False

for seq_idx in range(NUM_SEQUENCES):
    generator = torch.Generator().manual_seed(SEED_BASE + seq_idx)
    chosen = torch.randperm(len(single_token_words), generator=generator)[:HALF_LEN].tolist()
    words = [single_token_words[i][0] for i in chosen]
    ids = [single_token_words[i][1] for i in chosen]
    repeated_ids = ids + ids
    tokens = torch.tensor([repeated_ids], device=DEVICE)

    if not printed_example:
        print("\nExample repeated sequence:")
        print("  first copy: ", words)
        print("  token ids:  ", ids)
        print("  full sequence length:", len(repeated_ids))
        printed_example = True

    with torch.no_grad():
        _, cache = model.run_with_cache(tokens)

    # query positions: second copy excluding its final token (positions 12..22)
    query_positions = torch.arange(HALF_LEN, 2 * HALF_LEN - 1, device=DEVICE)
    # target positions: the token following the previous occurrence (positions 1..11)
    target_positions = torch.arange(1, HALF_LEN, device=DEVICE)

    for layer in range(NUM_LAYERS):
        pattern = cache[f"blocks.{layer}.attn.hook_pattern"][0]  # (heads, queries, keys)
        # Sanity check: each causal attention row sums to 1.
        if seq_idx == 0 and layer == 0:
            row_sums = pattern.sum(dim=-1)
            print("Attention pattern shape:", tuple(pattern.shape), "| row sums min/max:",
                  round(row_sums.min().item(), 6), round(row_sums.max().item(), 6))
        all_scores[seq_idx, layer] = pattern[:, query_positions, target_positions].mean(dim=-1)
        # Contrast: classic previous-token heads attend to the immediately preceding token.
        q_prev = torch.arange(1, 2 * HALF_LEN, device=DEVICE)
        prev_token_scores[seq_idx, layer] = pattern[:, q_prev, q_prev - 1].mean(dim=-1)

    del cache

mean_scores = all_scores.mean(dim=0)
std_scores = all_scores.std(dim=0)
mean_prev = prev_token_scores.mean(dim=0)

print("\nInduction score = mean attention from second-copy w_i to first-copy w_(i+1)")
print("(averaged over 11 positions and", NUM_SEQUENCES, "random repeated sequences)\n")

print("Per-layer mean over heads:")
for layer in range(NUM_LAYERS):
    print(f"  layer {layer:2d}: induction={mean_scores[layer].mean().item():.4f} | previous-token={mean_prev[layer].mean().item():.4f}")

print("\nTop 12 (layer, head) pairs by induction score:")
flat = mean_scores.flatten()
top_values, top_indices = torch.topk(flat, k=12)
for rank in range(12):
    idx = int(top_indices[rank])
    layer, head = divmod(idx, NUM_HEADS)
    print(f"  #{rank + 1:>2}: L{layer}.H{head}  score={mean_scores[layer, head].item():.4f} ± {std_scores[layer, head].item():.4f}")

print("\nTop 8 (layer, head) pairs by previous-token score (contrast):")
flat_prev = mean_prev.flatten()
top_prev_values, top_prev_indices = torch.topk(flat_prev, k=8)
for rank in range(8):
    idx = int(top_prev_indices[rank])
    layer, head = divmod(idx, NUM_HEADS)
    print(f"  #{rank + 1}: L{layer}.H{head}  previous-token score={mean_prev[layer, head].item():.4f}")

print("\nLayer x head induction score table (rows=layers, columns=heads H0..H11):")
print("       " + " ".join(f"H{h:<4d}" for h in range(NUM_HEADS)))
for layer in range(NUM_LAYERS):
    values = " ".join(f"{mean_scores[layer, head].item():.3f}" for head in range(NUM_HEADS))
    print(f"  L{layer:<2d}  {values}")

output_path = PROJECT_ROOT / "outputs" / "02_induction_scores.pt"
output_path.parent.mkdir(exist_ok=True)
torch.save({
    "induction_scores": all_scores.cpu(),
    "previous_token_scores": prev_token_scores.cpu(),
    "mean_induction": mean_scores.cpu(),
    "std_induction": std_scores.cpu(),
}, output_path)
print("\nSaved raw scores to:", output_path)
print("Experiment 02 finished.")
