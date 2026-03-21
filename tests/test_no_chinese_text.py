import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEXT_EXTENSIONS = {
    ".md",
    ".py",
    ".txt",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".cfg",
    ".ini",
    ".gitignore",
}


class TestNoChineseText(unittest.TestCase):
    def test_repository_contains_no_chinese_text(self):
        offenders = []
        for path in ROOT.rglob("*"):
            if not path.is_file():
                continue
            if path.parts and ".git" in path.parts:
                continue
            if path.suffix not in TEXT_EXTENSIONS and path.name not in {".gitignore"}:
                continue
            text = path.read_text(encoding="utf-8")
            if any("\u4e00" <= char <= "\u9fff" for char in text):
                offenders.append(str(path))
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
