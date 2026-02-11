import sys
from pathlib import Path

# Ensure `import peo_nn` works when running tests from repo root.
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'src'
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
