#!/usr/bin/env python3
"""Prefix every plain output line with a local timestamp.

Python log records already begin with a timestamp and pass through unchanged.
This filter is the final guarantee that build output, crashes, and stray native
output also carry a timestamp in the foreground runner.
"""

import re
import sys
from datetime import datetime

TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")


def main() -> int:
    for raw in sys.stdin:
        line = raw.rstrip("\r\n")
        if not TIMESTAMP.match(line):
            line = f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | {line}"
        print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

