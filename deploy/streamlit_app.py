"""Start file for Streamlit Community Cloud. Runs the same app with the lighter "cloud" settings."""

import os
import runpy
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("SCV_PROFILE", "cloud")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# After an upload the server has the new files but may keep the old `vision` code in its memory. The two do not
# fit together, so we drop the old code whenever the files are newer than what was loaded.
date = max(path.stat().st_mtime for path in (ROOT / "vision").glob("*.py"))
if getattr(sys, "scv_code_date", None) != date:
    for name in [name for name in sys.modules if name.split(".")[0] == "vision"]:
        del sys.modules[name]
    st.cache_resource.clear()
    sys.scv_code_date = date

runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
