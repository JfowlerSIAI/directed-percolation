"""Check the reported first appearances using a small run of the CLI."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class AnisotropicReportTests(unittest.TestCase):
    def test_new_orders_are_first_appearances(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.json"
            subprocess.run(
                [sys.executable, "analysis/aniso_hn.py", "4", "--check-order", "4",
                 "--out", str(output)],
                cwd=ROOT, check=True, stdout=subprocess.DEVNULL,
            )
            rows = json.loads(output.read_text())["H"]

        # Psi_2 first occurs in H_2 and persists in H_3. Psi_3 enters at H_4.
        self.assertEqual(rows["2"]["denominator"], {"1": 3, "2": 1})
        self.assertIn("2", rows["3"]["denominator"])
        self.assertIn("3", rows["4"]["denominator"])
        self.assertEqual([rows[str(j)]["new_orders"] for j in range(5)],
                         [[1], [], [2], [], [3]])


if __name__ == "__main__":
    unittest.main()
