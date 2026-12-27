"""After an upload the cloud server must not mix new files with old code from its memory."""

import os
import runpy
import sys
import types
from pathlib import Path

import pytest

START_FILE = Path(__file__).resolve().parents[1] / "deploy" / "streamlit_app.py"


@pytest.fixture
def pretend_server(monkeypatch):
    """Runs the start file without the real app, and undoes everything afterwards."""
    before = {name: module for name, module in sys.modules.items() if name.split(".")[0] == "vision"}
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("SCV_PROFILE", os.environ.get("SCV_PROFILE", "laptop"))
    monkeypatch.delattr(sys, "scv_code_date", raising=False)
    start = runpy.run_path
    monkeypatch.setattr(runpy, "run_path", lambda *args, **options: None)
    yield lambda: start(str(START_FILE))
    for name in [n for n in sys.modules if n.split(".")[0] == "vision"]:
        del sys.modules[name]
    sys.modules.update(before)


def test_old_program_parts_are_dropped_after_an_upload(pretend_server):
    old = sys.modules["vision.detectors"] = types.ModuleType("vision.detectors")
    pretend_server()
    assert sys.modules.get("vision.detectors") is not old


def test_nothing_is_dropped_while_the_files_stay_the_same(pretend_server):
    pretend_server()
    current = sys.modules["vision.detectors"] = types.ModuleType("vision.detectors")
    pretend_server()
    assert sys.modules["vision.detectors"] is current
