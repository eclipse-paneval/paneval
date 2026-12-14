# SPDX-License-Identifier: Apache-2.0
# AI disclosure: Regression tests generated with OpenAI Codex.

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from evalmm.evaluator import BaseEvaluator


class Sample:
    name = "sample"

    def get_annotation(self):
        return {
            "first": {"question_type": "multiple-choice", "answer": "A"},
            "second": {"question_type": "multiple-choice", "answer": "B"},
        }


class MultiInferenceTest(unittest.TestCase):
    def evaluate(self, first):
        rows = [
            {"question_id": "first", "answer": first},
            {
                "question_id": "second",
                "answer": {"inference_0": "B", "inference_1": "C"},
            },
        ]
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "sample.json").write_text(json.dumps(rows))
            results = BaseEvaluator().process(Sample(), tmp)
            saved = json.loads((base / "sample_evaluated.json").read_text())

        scored = {row["question_id"]: row for row in saved if "correct" in row}
        self.assertIn("second", scored)
        self.assertEqual(scored["second"]["answer"], rows[1]["answer"])
        self.assertEqual(scored["second"]["correct"], 0.5)
        return results, scored

    def test_rejected_first_row(self):
        results, scored = self.evaluate("Error code 429")
        self.assertNotIn("first", scored)
        self.assertEqual(results["reject_info"]["reject_number"], 1)
        self.assertEqual(results["accuracy"], 50.0)

    def test_rejected_first_inference(self):
        results, scored = self.evaluate(
            {"inference_0": "Error code 429", "inference_1": "A"}
        )
        self.assertEqual(scored["first"]["answer"], {"inference_1": "A"})
        self.assertEqual(results["accuracy"], 66.67)

    def test_no_rejections(self):
        results, scored = self.evaluate({"inference_0": "A", "inference_1": "A"})
        self.assertEqual(scored["first"]["correct"], 1.0)
        self.assertEqual(results["accuracy"], 75.0)
