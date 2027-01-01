"""Unit tests for the non-UI attention backend (run with standard unittest)."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from interp_lab import (
    NUM_HEADS,
    NUM_LAYERS,
    TOP_INDUCTION_CANDIDATES,
    analyze_prompt,
    find_candidate,
    head_attention_summary,
    load_model,
)


class AnalysisBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def test_default_prompt_shapes_causal_mask_and_prediction(self):
        result = analyze_prompt(self.model, "The opposite of hot is")
        self.assertEqual(result.tokens[0], "<bos>")
        self.assertEqual(result.seq_len, 6)
        self.assertEqual(result.token_ids[0], 50256)
        self.assertEqual(result.patterns.shape, (NUM_LAYERS, NUM_HEADS, 6, 6))
        self.assertEqual(result.patterns.dtype, np.float32)
        # Every causal attention row is a probability distribution.
        np.testing.assert_allclose(result.patterns.sum(axis=-1), 1.0, atol=1e-5)
        # No token may attend to a future position (strict upper triangle must be zero).
        future = np.triu(result.patterns, k=1)
        self.assertLess(float(np.abs(future).max()), 1e-6)
        # The cached pretrained model predicts " cold" as the top next token.
        self.assertEqual(result.next_tokens[0].token.strip(), "cold")
        self.assertGreater(result.next_tokens[0].probability, 0.08)
        probs = [item.probability for item in result.next_tokens]
        self.assertEqual(probs, sorted(probs, reverse=True))
        self.assertLessEqual(sum(probs), 1.0 + 1e-6)
        self.assertGreater(result.elapsed_ms, 0.0)

    def test_changing_prompt_changes_tokens_and_shapes(self):
        short = analyze_prompt(self.model, "Hello world")
        self.assertEqual(short.tokens, ["<bos>", "Hello", " world"])
        self.assertEqual(short.patterns.shape, (NUM_LAYERS, NUM_HEADS, 3, 3))
        other = analyze_prompt(self.model, "The opposite of hot is")
        self.assertNotEqual(short.tokens, other.tokens)

    def test_truncation_bounds_memory_and_is_reported(self):
        result = analyze_prompt(self.model, "word " * 100, max_tokens=16)
        self.assertTrue(result.truncated)
        self.assertEqual(result.seq_len, 16)
        self.assertEqual(result.patterns.shape, (NUM_LAYERS, NUM_HEADS, 16, 16))

    def test_empty_prompt_is_rejected(self):
        with self.assertRaises(ValueError):
            analyze_prompt(self.model, "   ")

    def test_head_attention_summary(self):
        pattern = np.array([[1.0, 0.0], [0.8, 0.2]], dtype=np.float32)
        summary = head_attention_summary(pattern)
        self.assertAlmostEqual(summary["previous_token_attention"], 0.8, places=6)
        self.assertAlmostEqual(summary["self_attention"], 0.6, places=6)
        self.assertEqual(summary["last_query_most_attended_key"], 0)
        self.assertAlmostEqual(summary["last_query_most_attended_weight"], 0.8, places=6)

    def test_saved_candidate_ranking(self):
        self.assertEqual(len(TOP_INDUCTION_CANDIDATES), 5)
        self.assertEqual(find_candidate(5, 5).mean_induction_score, 0.8982)
        self.assertIsNone(find_candidate(0, 0))
        scores = [c.mean_induction_score for c in TOP_INDUCTION_CANDIDATES]
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
