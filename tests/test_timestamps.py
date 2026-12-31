from __future__ import annotations

import re
import subprocess
import sys
import unittest

from tests.helpers import ROOT


class TimestampFilterTests(unittest.TestCase):
    def test_every_line_gets_exactly_one_timestamp(self) -> None:
        script = ROOT / "scripts" / "timestamp_filter.py"
        sample = (
            "2026-12-30 21:00:00 | INFO  | cycle | already stamped\n"
            "plain build line\n"
            "\n"
            "Traceback (most recent call last):\n"
        )
        completed = subprocess.run(
            [sys.executable, str(script)],
            input=sample,
            text=True,
            capture_output=True,
            check=True,
        )
        lines = completed.stdout.splitlines()
        self.assertEqual(len(lines), 4)
        pattern = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| ")
        for line in lines:
            self.assertRegex(line, pattern)
        self.assertEqual(lines[0], "2026-12-30 21:00:00 | INFO  | cycle | already stamped")
        self.assertIn("plain build line", lines[1])
        self.assertIn("Traceback", lines[3])


if __name__ == "__main__":
    unittest.main()

