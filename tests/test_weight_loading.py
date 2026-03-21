import hashlib
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEIGHT_PATH = ROOT / "weights" / "migu_net_public_weights.pt"
EXPECTED_SHA256 = "c60ad25b938bebc0cc50804bb96178649c3b9eba96f442d8ec4aa371830fd432"


class TestPublicWeightRelease(unittest.TestCase):
    def test_public_weight_exists_and_matches_hash(self):
        self.assertTrue(WEIGHT_PATH.exists(), f"missing release weight: {WEIGHT_PATH}")
        digest = hashlib.sha256(WEIGHT_PATH.read_bytes()).hexdigest()
        self.assertEqual(digest, EXPECTED_SHA256)


if __name__ == "__main__":
    unittest.main()
