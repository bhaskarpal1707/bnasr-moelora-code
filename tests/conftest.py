import sys
from pathlib import Path

# Make `from src.data...` imports work regardless of where pytest is invoked
# from, without requiring the package to be pip-installed.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
