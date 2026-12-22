import json
import tempfile
import unittest
from pathlib import Path

from worldtruth.evaluation.reports import EvaluationReport


class ReportTests(unittest.TestCase):
    rows = ({"reference": "sample.mp4", "id": "trial"},)

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "result.json"
        self.metrics = {"FEP": "match", "VAM": {"count": 1, "valid": 2, "unknown": 0}, "SC": 0.8}
        self.report = EvaluationReport(list(self.metrics), 1, track="T", judge="replay", reasoning_effort=None)

    def resume(self):
        saved = {"checkpoint": {"signature": "run"}, "pairs": [{"id": "trial", "metrics": self.metrics}]}
        self.path.write_text(json.dumps(saved), encoding="utf-8")
        self.report.resume(self.path, "run", self.rows)

    def test_invalid_verdict_is_not_a_negative_vote(self):
        self.metrics["FEP"] = "malformed"
        with self.assertRaisesRegex(ValueError, "FEP"):
            self.resume()
        self.assertEqual(self.report.pairs, [])

    def test_impossible_anomaly_totals(self):
        for key, value in [("count", 3), ("valid", -1), ("unknown", True), ("count", 0.5)]:
            with self.subTest(key=key, value=value):
                self.metrics["VAM"] = {"count": 1, "valid": 2, "unknown": 0}
                self.metrics["VAM"][key] = value
                with self.assertRaisesRegex(ValueError, "VAM"):
                    self.resume()

    def test_incomplete_counts_are_rejected_for_each_anomaly_metric(self):
        for name in ("VAM", "WPA", "VSD", "OPA"):
            with self.subTest(name=name):
                self.metrics = {name: {"count": 0, "valid": 1}}
                self.report.selected = [name]
                with self.assertRaisesRegex(ValueError, name):
                    self.resume()

    def test_invalid_scalar(self):
        for score in (None, True, float("nan"), float("inf"), "0.8"):
            self.metrics["SC"] = score
            with self.assertRaisesRegex(ValueError, "SC"):
                self.resume()

    def test_valid_checkpoint_and_unknown_denominator(self):
        self.metrics["FEP"] = "unknown"
        self.resume()
        self.report.save(self.path)
        summary = json.loads(self.path.read_text())["summary"]
        self.assertIsNone(summary["FEP"]["percent"])
        self.assertEqual(summary["VAM"], self.metrics["VAM"])
        self.assertEqual(summary["SC"], 0.8)

    def test_truncated_inputs_cannot_restore_extra_pairs(self):
        self.resume()
        other = EvaluationReport(list(self.metrics), 1, track="T", judge="replay", reasoning_effort=None)
        with self.assertRaises(ValueError):
            other.resume(self.path, "run", [])
        self.assertEqual(other.pairs, [])
