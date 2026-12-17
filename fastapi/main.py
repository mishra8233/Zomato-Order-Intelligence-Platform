"""Backward-compatible entry-point preserving `uvicorn main:app --app-dir fastapi`.

Delegates directly to the canonical non-shadowing `app.main` module so both
`uvicorn app.main:app` and `uvicorn main:app --app-dir fastapi` serve identical upgraded models.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_orig_sys_path = list(sys.path)
sys.path = [p for p in sys.path if Path(p or ".").resolve() != PROJECT_ROOT]
import fastapi as _fastapi_pkg  # noqa: F401, E402

sys.path = _orig_sys_path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import app, lifespan, service  # noqa: E402

__all__ = ["app", "lifespan", "service"]
