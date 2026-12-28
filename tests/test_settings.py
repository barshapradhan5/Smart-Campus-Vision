"""One settings file, with a lighter version for the small cloud server."""

import pytest

from vision.detectors import available_models
from vision.settings import load_settings


@pytest.mark.parametrize("profile", ["laptop", "cloud"])
def test_the_chosen_models_are_part_of_the_project(profile):
    settings = load_settings(profile)
    for model in (settings.model, settings.photo_model):
        assert model in (None, "auto") or model in available_models()  # a pair counts only with both of its models


def test_cloud_settings_use_a_small_model_and_few_threads():
    cloud = load_settings("cloud")
    assert cloud.device == "CPU" and cloud.threads == 2 and cloud.camera_width < load_settings("laptop").camera_width


def test_unknown_profile_is_an_error():
    with pytest.raises(ValueError, match="laptop"):
        load_settings("toaster")
