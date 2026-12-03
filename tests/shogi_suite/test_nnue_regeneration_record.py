"""Check the published NNUE measurements against their supplied summary."""

from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "hasami_learn/nnue"
STEM = "nnue-regeneration-2026-12-03"


def table_rows(document, header):
    """Read the contiguous Markdown table following an exact header."""
    lines = document.splitlines()
    begin = lines.index(header) + 2
    rows = []
    for line in lines[begin:]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip("|").split("|")])
    return rows


def score_percent(counts):
    """Format the score with half draws and decimal half-up rounding."""
    wins, losses, draws = counts
    score = Decimal(100) * (Decimal(wins) + Decimal(draws) / 2) / sum(counts)
    return f"{score.quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)}%"


class NnueRegenerationRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.document = (EVIDENCE / f"{STEM}.md").read_text(encoding="utf-8")
        cls.json_text = (EVIDENCE / f"{STEM}.json").read_text(encoding="utf-8")
        cls.summary = json.loads(cls.json_text)

    def test_comparisons_match_summary(self):
        current = self.summary["date"]
        previous = self.summary["previous"]["date"]
        rows = table_rows(self.document,
                          f"| Features | Budget | Games | {current} W / L / D | Score | "
                          f"{previous} W / L / D | Score |")
        budgets = {"1,000 nodes": "nodes1000", "10,000 nodes": "nodes10000", "10 ms": "time10ms"}
        variants = self.summary["training"]["variants"]
        expected_keys = {(variant, budget) for variant in variants for budget in budgets}
        self.assertEqual(len(rows), len(expected_keys))
        self.assertEqual({(row[0], row[1]) for row in rows}, expected_keys)
        for variant, budget, games, current_counts, current_score, old_counts, old_score in rows:
            with self.subTest(variant=variant, budget=budget):
                match = variants[variant]["matches"][budgets[budget]]
                counts = [int(count.strip()) for count in current_counts.split("/")]
                self.assertEqual(counts, [match[key] for key in ("wins", "losses", "draws")])
                self.assertEqual(int(games), match["games"])
                self.assertEqual(sum(counts), int(games))
                self.assertEqual(current_score, score_percent(counts))
                self.assertAlmostEqual((counts[0] + counts[2] / 2) / int(games), match["score_rate"])
                before = self.summary["previous"][variant]["matches"][budgets[budget]]
                self.assertEqual([int(count.strip()) for count in old_counts.split("/")], before)
                self.assertEqual(sum(before), int(games))
                self.assertEqual(old_score, score_percent(before))

    def test_epoch_measurements_match_summary(self):
        rows = table_rows(self.document,
                          "| Features | Epoch | Train loss | Validation loss | Teacher correlation |")
        expected = {(variant, str(metric["epoch"])): metric
                    for variant, data in self.summary["training"]["variants"].items()
                    for metric in data["metrics"]}
        self.assertEqual(len(rows), len(expected))
        self.assertEqual({(row[0], row[1]) for row in rows}, set(expected))
        for variant, epoch, *values in rows:
            with self.subTest(variant=variant, epoch=epoch):
                metric = expected[variant, epoch]
                self.assertEqual(values, [f"{metric[key]:.6f}" for key in
                                          ("train_loss", "validation_loss", "teacher_correlation")])

    def test_document_and_summary_use_relative_paths(self):
        absolute_path = re.compile(r'''(?:^|[\s"'`(<>=|])(?:/(?!\s)|[A-Za-z]:[\\/]|\\\\)''')
        for name, text in (("document", self.document), ("summary", self.json_text)):
            with self.subTest(file=name):
                self.assertIsNone(absolute_path.search(text))


if __name__ == "__main__":
    unittest.main()
