"""pytest config: make sure qmlx is importable when tests run from any cwd."""

import sys
import os

# Add repo root to sys.path
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
