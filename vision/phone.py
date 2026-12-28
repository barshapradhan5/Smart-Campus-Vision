"""An Android phone as the camera, over a USB cable. No Wi-Fi is needed, and no app on the phone.

    phone's camera -> page in the phone's browser -> USB cable -> small server on this laptop -> dashboard

Google's USB tool (adb) lets the phone reach this laptop's server under the name "localhost". Browsers allow a page
on "localhost" to use the camera. The server can be reached from this laptop only, takes pictures only with the
right key, and keeps nothing but the newest picture.
"""

from __future__ import annotations

import io
import os
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
import zipfile
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from vision.detectors import CACHE_DIR

PORT = 8765  # always the same, so the phone's browser remembers that this page may use the camera
TOO_OLD = 2.0  # seconds; an older picture is not live any more
LARGEST = 3_000_000  # bytes; our pictures have about 100,000
PAGE = Path(__file__).with_name("phone.html")
TOOL_FOLDER = CACHE_DIR / "platform-tools"
TOOL_ADDRESS = "https://dl.google.com/android/repository/platform-tools-latest-{}.zip"


class PhoneCamera:
    """Receives the phone's pictures. One for the whole app, because there is one phone at the cable."""

    def __init__(self, port: int = PORT) -> None:
        self.key = "".join(secrets.choice("abcdefghjkmnpqrstuvwxyz23456789") for _ in range(8))  # easy to type
        self.wanted = False  # is the dashboard using the phone right now?
        self.received = 0
        self.opened_on: str | None = None  # the phone that has our page open
        self._picture: np.ndarray | None = None
        self._arrived = self._last_contact = float("-inf")
        self._times: deque[float] = deque(maxlen=30)
        self._lock = threading.Lock()
        handler = type("Handler", (_Handler,), {"camera": self})
        try:
            self.server = _Server(("127.0.0.1", port), handler)
        except OSError:  # a second copy of the app is running
            self.server = _Server(("127.0.0.1", 0), handler)
        self.port: int = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, name="phone", daemon=True).start()

    def receive(self, picture: np.ndarray) -> None:
        now = time.monotonic()
        with self._lock:
            self._last_contact = now
            self.received += 1
            if self.wanted:  # otherwise the picture is thrown away at once
                self._picture, self._arrived = picture, now
                self._times.append(now)

    def newest(self) -> np.ndarray | None:
        """The live picture, or None when nothing has arrived lately."""
        with self._lock:
            return self._picture if time.monotonic() - self._arrived < TOO_OLD else None

    @property
    def address(self) -> str:
        """Our page, as seen from the phone."""
        return f"localhost:{self.port}/?key={self.key}"

    @property
    def in_touch(self) -> bool:
        """The page on the phone is open and reaches us, even if its pictures are not needed at the moment."""
        return time.monotonic() - self._last_contact < TOO_OLD

    @property
    def rate(self) -> float:
        """Pictures per second."""
        with self._lock:
            span = self._times[-1] - self._times[0] if len(self._times) > 1 else 0.0
            return (len(self._times) - 1) / span if span else 0.0

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = sys.platform != "win32"  # on Windows this would let two programs share one port


class _Handler(BaseHTTPRequestHandler):
    camera: PhoneCamera
    protocol_version = "HTTP/1.1"  # one connection for all pictures is faster than a new one for each
    timeout = 10  # seconds; a silent connection is closed

    def do_GET(self) -> None:
        if self._has_key():
            self._answer(200, PAGE.read_text(encoding="utf-8"), "text/html; charset=utf-8")
        else:
            self._answer(403, "Please open this page from the dashboard.")

    def do_POST(self) -> None:
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or int(length) > 2 * LARGEST:  # do not even start to read it
            self.close_connection = True
            self._answer(413 if length.isdecimal() else 400, "unsuitable length")
            return
        size = int(length)
        data = self.rfile.read(size)
        if urlsplit(self.path).path != "/picture":
            self._answer(404, "unknown")
        elif not self._has_key():
            self._answer(403, "wrong key")
        elif size > LARGEST:
            self._answer(413, "too large")
        else:
            picture = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
            if picture is None:
                self._answer(400, "not a picture")
            else:
                self.camera.receive(picture)
                self._answer(200, "more" if self.camera.wanted else "pause")

    def _has_key(self) -> bool:
        given = parse_qs(urlsplit(self.path).query).get("key", [""])[0]
        return secrets.compare_digest(given.encode(), self.camera.key.encode())

    def _answer(self, status: int, text: str, kind: str = "text/plain; charset=utf-8") -> None:
        data = text.encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_) -> None:
        """Thirty lines per second would hide everything else in the window."""


# ---------------------------------------------------------------- the USB cable


def tool() -> str | None:
    """Google's adb: the one named in SCV_ADB, our own copy, or one that is already installed."""
    own = TOOL_FOLDER / ("adb.exe" if sys.platform == "win32" else "adb")
    return os.environ.get("SCV_ADB") or (str(own) if own.exists() else shutil.which("adb"))


def fetch_tool() -> None:
    """Get adb from Google, about 8 MB. Needed once, the first time a phone is used."""
    system = {"win32": "windows", "darwin": "darwin"}.get(sys.platform, "linux")
    with urllib.request.urlopen(TOOL_ADDRESS.format(system), timeout=60) as answer:
        archive = zipfile.ZipFile(io.BytesIO(answer.read()))
    TOOL_FOLDER.mkdir(parents=True, exist_ok=True)
    for name in archive.namelist():
        if Path(name).name in ("adb", "adb.exe", "AdbWinApi.dll", "AdbWinUsbApi.dll"):
            file = TOOL_FOLDER / Path(name).name
            file.write_bytes(archive.read(name))
            file.chmod(0o755)


def adb(*arguments: str) -> subprocess.CompletedProcess:
    hidden = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    return subprocess.run([str(tool()), *arguments], capture_output=True, text=True, timeout=20, **hidden)


def connect(camera: PhoneCamera) -> str:
    """Open our page on the phone. Returns "ready", or what is missing: "no tool", "no phone" or "not allowed".

    Can be called again and again. The page is opened once each time a phone is plugged in.
    """
    if tool() is None:
        return "no tool"
    lines = adb("devices").stdout.splitlines()
    states = dict(line.split("\t")[:2] for line in lines if "\t" in line)
    phone = next((name for name, state in states.items() if state == "device"), None)
    if phone is None:
        camera.opened_on = None
        return "not allowed" if "unauthorized" in states.values() else "no phone"
    if camera.opened_on != phone:
        adb("-s", phone, "reverse", f"tcp:{camera.port}", f"tcp:{camera.port}")
        view = ("-s", phone, "shell", "am", "start", "-a", "android.intent.action.VIEW")
        view = (*view, "-d", f"'http://{camera.address}'")
        answer = adb(*view, "-p", "com.android.chrome")
        if "Error" in answer.stdout + answer.stderr:  # no Chrome on this phone
            adb(*view)
        camera.opened_on = phone
    return "ready"
