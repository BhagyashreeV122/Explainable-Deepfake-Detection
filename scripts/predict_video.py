"""Top-level command line script for video deepfake detection and timeline generation."""

import sys
from pathlib import Path

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.video_pipeline import main

if __name__ == "__main__":
    main()

