"""One settings file, with a lighter version for the small cloud server."""

import pytest

from vision.settings import load_settings


def test_laptop_settings_let_the_app_choose_the_model():
    assert load_settings("laptop").model == "auto"


def test_cloud_settings_use_a_small_model_and_few_threads():
    cloud = load_settings("cloud")
    assert cloud.device == "CPU" and cloud.threads == 2 and cloud.camera_width < load_settings("laptop").camera_width


def test_unknown_profile_is_an_error():
    with pytest.raises(ValueError, match="laptop"):
        load_settings("toaster")
