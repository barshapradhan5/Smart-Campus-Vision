"""Reads config.yaml. The profile is "laptop" unless SCV_PROFILE says otherwise."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


@dataclass(frozen=True)
class Settings:
    model: str
    photo_model: str | None
    device: str
    threads: int | None
    camera_width: int
    camera_height: int
    camera_fps: int
    video_kilobits: int | None
    slider: float
    capacity: int
    wait_seconds: float


def load_settings(profile: str | None = None) -> Settings:
    profile = profile or os.environ.get("SCV_PROFILE", "laptop")
    profiles = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if profile not in profiles:
        raise ValueError(f"Unknown profile {profile!r}. Choose one of: {', '.join(profiles)}")
    return Settings(**profiles[profile])
