"""Headless interaction tests for the Streamlit interface using its AppTest harness."""

import sys
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
APP_PATH = ROOT / "app.py"


def run_app():
    return AppTest.from_file(str(APP_PATH), default_timeout=120).run()


class AttentionAppTests(unittest.TestCase):
    def test_initial_render_has_live_analysis_and_evidence(self):
        at = run_app()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual(len(at.text_area), 1)
        self.assertEqual(at.text_area[0].value, "The opposite of hot is")
        self.assertEqual([(s.label, s.value) for s in at.selectbox], [("Layer", 5), ("Head", 5)])
        metrics = {m.label: m.value for m in at.metric}
        self.assertEqual(metrics["Tokens processed"], "6")
        self.assertEqual(metrics["Layers × heads"], "12 × 12")
        self.assertIn(metrics["Model device"], {"CUDA", "CPU"})
        self.assertEqual(metrics["Attention to previous token"], "20.1%")
        self.assertEqual(len(at.tabs), 3)
        # Three benchmark figures + one live matplotlib heatmap.
        self.assertEqual(len(at.image), 4)
        self.assertEqual(len(at.dataframe), 1)
        self.assertEqual(len(at.error), 0)

    def test_preset_button_updates_selected_head_and_metrics(self):
        at = run_app()
        preset = next(b for b in at.button if "L4.H11" in b.label)
        preset.click().run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual([(s.label, s.value) for s in at.selectbox], [("Layer", 4), ("Head", 11)])
        metrics = {m.label: m.value for m in at.metric}
        # On the 6-token default prompt, L4.H11 is a strong previous-token head.
        self.assertEqual(metrics["Attention to previous token"], "100.0%")

    def test_new_prompt_is_reanalyzed(self):
        at = run_app()
        at.text_area[0].set_value("The capital of France is")
        submit = next(b for b in at.button if b.label == "Analyze attention")
        submit.click()
        at.run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual(at.text_area[0].value, "The capital of France is")
        self.assertTrue(any("The capital of France is" in c.value for c in at.caption))
        self.assertEqual(len(at.error), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
