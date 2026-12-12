# Copyright (c) 2026 Manideep Gouraram. MIT License.

"""Pytest bootstrap: make the project root importable.

Ensures `reliable_gate`, `scripted_client`, and the demo module are
importable from the tests without installing the project.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
