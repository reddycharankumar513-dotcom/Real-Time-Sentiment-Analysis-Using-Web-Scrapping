import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from app.api.main import app
except Exception:
    traceback.print_exc(file=sys.stderr)
    raise

__all__ = ["app"]
