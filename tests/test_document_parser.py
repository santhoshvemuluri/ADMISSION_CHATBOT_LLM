"""Unit tests for BrochureParser (compatible with both pytest and unittest)."""

from pathlib import Path
import unittest

from src.config import BROCHURE_PATH
from src.document_parser import BrochureParser


class TestBrochureParser(unittest.TestCase):
    def setUp(self):
        self.parser = BrochureParser()

    def test_parse_brochure_file_extracts_all_sections(self):
        chunks = self.parser.parse_file(BROCHURE_PATH)
        self.assertEqual(len(chunks), 11)
        sections = [c.section for c in chunks]
        self.assertIn("Fee Structure", sections)
        self.assertIn("Placements and Career Support", sections)

    def test_parse_empty_text_returns_empty_list(self):
        self.assertEqual(self.parser.parse_text("   "), [])

    def test_parse_unstructured_text_falls_back_to_general(self):
        chunks = self.parser.parse_text("Simple brochure text without section headers.")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].section, "General")

    def test_missing_file_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            self.parser.parse_file(Path("data/nonexistent_brochure.txt"))


if __name__ == "__main__":
    unittest.main()
