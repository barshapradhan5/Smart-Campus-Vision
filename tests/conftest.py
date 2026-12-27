import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pytest_configure(config):
    config.addinivalue_line("markers", "models: needs the converted models in models/")
    config.addinivalue_line("markers", "browser: opens the app in Chrome with a simulated webcam")
