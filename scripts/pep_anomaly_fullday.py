#!/usr/bin/env python3
"""Compatibility entrypoint for the Round 1 PEP anomaly plotter."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.round1.pep_anomaly_fullday import main


if __name__ == "__main__":
    main()
