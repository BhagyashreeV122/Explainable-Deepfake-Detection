"""FaceForensics++ data preparation script (backward-compatibility wrapper for prepare_data.py)."""

import sys
from pathlib import Path

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_data import main

if __name__ == "__main__":
    # If no dataset flag is specified, default to ffpp for backward compatibility
    if not any(arg.startswith("--dataset") for arg in sys.argv):
        sys.argv.extend(["--dataset", "ffpp"])
    main()
