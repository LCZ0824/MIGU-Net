import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
README_PATH = ROOT / "README.md"
REFERENCE_PATH = ROOT / "results" / "public_metrics_reference.json"


class TestPublicMetricsAlignment(unittest.TestCase):
    def test_reference_file_exists(self):
        self.assertTrue(REFERENCE_PATH.exists(), f"missing reference file: {REFERENCE_PATH}")

    def test_readme_mentions_paper_aligned_public_metrics(self):
        self.assertTrue(README_PATH.exists(), f"missing README: {README_PATH}")
        text = README_PATH.read_text(encoding="utf-8")
        self.assertIn("14.38 dB", text)
        self.assertIn("0.9642", text)

    def test_reference_json_contains_required_keys(self):
        self.assertTrue(REFERENCE_PATH.exists(), f"missing reference file: {REFERENCE_PATH}")
        payload = json.loads(REFERENCE_PATH.read_text(encoding="utf-8"))
        for key in ["weight_sha256", "paper_display_metrics", "verification_status"]:
            self.assertIn(key, payload)
        self.assertTrue(payload["verification_status"]["paper_aligned"])
        self.assertEqual(payload["paper_display_metrics"]["ImSNR"], "14.38 dB")
        self.assertEqual(payload["paper_display_metrics"]["CosSim"], "0.9642")


if __name__ == "__main__":
    unittest.main()
