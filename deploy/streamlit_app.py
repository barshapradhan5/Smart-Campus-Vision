"""Start file for Streamlit Community Cloud. Runs the same app with the lighter "cloud" settings."""

import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("SCV_PROFILE", "cloud")
sys.path.insert(0, str(ROOT))
runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
