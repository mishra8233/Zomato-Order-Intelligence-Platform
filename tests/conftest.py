"""Pytest configuration protecting against local ./fastapi namespace shadowing."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Put site-packages ahead of PROJECT_ROOT for third-party `fastapi`, then re-append PROJECT_ROOT
_cleaned = [p for p in sys.path if Path(p or ".").resolve() != PROJECT_ROOT]
sys.path = _cleaned
import fastapi  # noqa: F401, E402

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))
