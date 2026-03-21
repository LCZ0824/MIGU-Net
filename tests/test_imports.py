import importlib
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


class TestPublicRepoImports(unittest.TestCase):
    def test_package_imports(self):
        module = importlib.import_module("migu_net")
        self.assertIsNotNone(module)

    def test_model_imports(self):
        module = importlib.import_module("migu_net.model")
        self.assertTrue(hasattr(module, "InceptionMambaUNet"))

    def test_infer_script_imports(self):
        module = importlib.import_module("scripts.infer_example")
        self.assertTrue(hasattr(module, "run_inference"))


if __name__ == "__main__":
    unittest.main()
