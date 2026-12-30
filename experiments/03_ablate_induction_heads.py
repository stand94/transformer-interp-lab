"""实验 03：消融归纳头候选，检验它们与复制行为的因果关系。

实验 02 只看到某些头“把注意力放到前一次出现之后”的相关性。
这里采用 zero ablation：在前向传播时把指定注意力头的输出 z 置零，
再看模型预测重复序列第二段的准确率和交叉熵损失如何变化。

关键对照：
- 第一段（first copy）的预测不受归纳头帮助，因为它还没有出现过重复；
  好的候选消融后应当主要损伤第二段，而不是让整个模型崩掉。
- 消融一个归纳得分很低的对照头，影响应明显更小。
"""

import json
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
import torch.nn.functional as F
from transformer_lens import TransformerBridge

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_SEQUENCES = 8
SEED_BASE = 1234
HALF_LEN = 12

WORD_POOL = [
    " apple", " river", " cloud", " stone", " happy", " green", " chair", " music",
    " table", " light", " dream", " train", " bread", " queen", " silver", " garden",
    " orange", " window", " planet", " bottle", " market", " forest", " summer", " winter",
    " coffee", " bridge", " doctor", " golden", " yellow", " mountain", " morning", " evening",
]


def build_sequences(tokenizer):
    pool = []
    for word in WORD_POOL:
        ids = tokenizer.encode(word, add_special_tokens=False)
        if len(ids) == 1:
            pool.append((word.strip(), ids[0]))
    sequences = []
    for seq_idx in range(NUM_SEQUENCES):
        generator = torch.Generator().manual_seed(SEED_BASE + seq_idx)
        chosen = torch.randperm(len(pool), generator=generator)[:HALF_LEN].tolist()
        words = [pool[i][0] for i in chosen]
        ids = [pool[i][1] for i in chosen]
        sequences.append((words, ids + ids))
    return sequences


def ablate_head(layer, head):
    hook_name = f"blocks.{layer}.attn.hook_z"

    def hook_fn(value, hook):
        # value: (batch, seq_len, n_heads, d_head)
        value = value.clone()
        value[:, :, head, :] = 0.0
        return value

    return hook_name, hook_fn


@torch.no_grad()
def evaluate(model, sequences, heads_to_ablate):
    hooks = [ablate_head(layer, head) for layer, head in heads_to_ablate]
    records = []
    per_sequence = []
    for words, ids in sequences:
        tokens = torch.tensor([ids], device=DEVICE)
        logits = model.run_with_hooks(tokens, fwd_hooks=hooks)
        if isinstance(logits, tuple):
            logits = logits[0]
        # Second copy: logits at positions 11..22 predict w0..w11 at 12..23.
        second_logits = logits[0, HALF_LEN - 1 : 2 * HALF_LEN - 1, :]
        second_targets = tokens[0, HALF_LEN : 2 * HALF_LEN]
        second_loss = F.cross_entropy(second_logits, second_targets).item()
        second_acc = (second_logits.argmax(dim=-1) == second_targets).float().mean().item()
        # Position w0 asks the model to predict the first token of the second
        # copy from the last token of the first copy; there is no earlier
        # repetition cue for that wraparound, so report the remaining 11
        # positions separately as a cleaner induction-sensitive measure.
        second_loss_rest = F.cross_entropy(second_logits[1:], second_targets[1:]).item()
        second_acc_rest = (second_logits[1:].argmax(dim=-1) == second_targets[1:]).float().mean().item()
        # First copy: logits at positions 0..10 predict tokens 1..11.
        first_logits = logits[0, : HALF_LEN - 1, :]
        first_targets = tokens[0, 1:HALF_LEN]
        first_loss = F.cross_entropy(first_logits, first_targets).item()
        first_acc = (first_logits.argmax(dim=-1) == first_targets).float().mean().item()
        records.append((second_loss, second_acc, second_loss_rest, second_acc_rest, first_loss, first_acc))
        per_sequence.append({
            "words": words,
            "second_loss": second_loss,
            "second_accuracy": second_acc,
            "second_loss_rest": second_loss_rest,
            "second_accuracy_rest": second_acc_rest,
            "first_loss": first_loss,
            "first_accuracy": first_acc,
            "correct_second_positions": (second_logits.argmax(dim=-1) == second_targets).tolist(),
        })
    values = torch.tensor(records)
    means = values.mean(dim=0)
    return {
        "second_loss": means[0].item(),
        "second_accuracy": means[1].item(),
        "second_loss_rest": means[2].item(),
        "second_accuracy_rest": means[3].item(),
        "first_loss": means[4].item(),
        "first_accuracy": means[5].item(),
        "per_sequence": per_sequence,
    }


def main():
    print("Loading GPT-2 Small...", flush=True)
    model = TransformerBridge.boot_transformers("gpt2", device=DEVICE, dtype=torch.float32)
    model.eval()
    sequences = build_sequences(model.tokenizer)

    candidates = [(5, 5), (6, 9), (5, 1), (7, 10), (7, 2)]
    conditions = [
        ("baseline", []),
        ("single L5.H5", [(5, 5)]),
        ("single L6.H9", [(6, 9)]),
        ("single L5.H1", [(5, 1)]),
        ("single L7.H10", [(7, 10)]),
        ("single L7.H2", [(7, 2)]),
        ("control single L2.H0 (low induction)", [(2, 0)]),
        ("control single L5.H7 (same-layer low induction)", [(5, 7)]),
        ("control single L6.H11 (same-layer low induction)", [(6, 11)]),
        ("control single L7.H4 (same-layer low induction)", [(7, 4)]),
        ("top2: L5.H5 + L6.H9", [(5, 5), (6, 9)]),
        ("top3: + L5.H1", candidates[:3]),
        ("top4: + L7.H10", candidates[:4]),
        ("top5: all five", candidates),
        ("control trio: L5.H7 + L6.H11 + L7.H4", [(5, 7), (6, 11), (7, 4)]),
    ]
    evaluated = {}
    results = []
    print("\nAblation results (zero out head output z before output projection):\n")
    print(f"{'condition':<50} {'2nd loss':>9} {'2nd acc':>8} {'rest loss':>9} {'rest acc':>8} {'1st loss':>9} {'1st acc':>8}")
    baseline = None
    for name, heads in conditions:
        key = tuple(heads)
        if key not in evaluated:
            evaluated[key] = evaluate(model, sequences, heads)
        metrics = evaluated[key]
        if name == "baseline":
            baseline = metrics
        label = "baseline (no ablation)" if name == "baseline" else name
        print(
            f"{label:<50} {metrics['second_loss']:>9.4f} {metrics['second_accuracy']:>8.3f} "
            f"{metrics['second_loss_rest']:>9.4f} {metrics['second_accuracy_rest']:>8.3f} "
            f"{metrics['first_loss']:>9.4f} {metrics['first_accuracy']:>8.3f}",
            flush=True,
        )
        results.append({"condition": label, "ablated_heads": [[l, h] for l, h in heads], **{k: v for k, v in metrics.items() if k != "per_sequence"}})

    # Print per-position accuracy for baseline and top5 to show the effect is
    # concentrated on the repeated (induction) part.
    base_pos = []
    top5_pos = []
    for rec in baseline["per_sequence"]:
        base_pos.append(rec["correct_second_positions"])
    for rec in evaluated[tuple(candidates)]["per_sequence"]:
        top5_pos.append(rec["correct_second_positions"])
    base_tensor = torch.tensor(base_pos, dtype=torch.float32).mean(dim=0)
    top_tensor = torch.tensor(top5_pos, dtype=torch.float32).mean(dim=0)
    print("\nPer-position top-1 accuracy on second copy (predict w0..w11):")
    print("  position:", " ".join(f"w{i:<2d}" for i in range(HALF_LEN)))
    print("  baseline:", " ".join(f"{v:.2f}" for v in base_tensor.tolist()))
    print("  top5 abl:", " ".join(f"{v:.2f}" for v in top_tensor.tolist()))

    out_path = PROJECT_ROOT / "outputs" / "03_ablation_results.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps({"baseline": baseline, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved results to:", out_path)
    print("Experiment 03 finished.")


if __name__ == "__main__":
    main()
