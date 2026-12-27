"""The copy for the other laptop must not carry secrets or files tied to this computer."""

import zipfile

from tools.make_zip import pack


def test_secrets_and_machine_files_stay_behind(tmp_path):
    top = tmp_path / "Presear Object"
    app = top / "smart-campus-vision"
    for name, text in {
        "app.py": "print()",
        "models/yolo26m/model.xml": "<net/>",
        ".venv/Scripts/python.exe": "x",
        "cache/machine.json": "{}",
        "data/photos/a.jpg": "x",
        ".streamlit/secrets.toml": "KEY='x'",
        "notes.txt": "my token is ghp_" + "a" * 36,
    }.items():
        (app / name).parent.mkdir(parents=True, exist_ok=True)
        (app / name).write_text(text)
    (top / "My Github details.txt").write_text("anything")
    (top / "BUILD_GUIDE.md").write_text("guide")

    count, held_back = pack(top, tmp_path / "copy.zip")

    names = zipfile.ZipFile(tmp_path / "copy.zip").namelist()
    assert sorted(names) == [
        "Presear Object/BUILD_GUIDE.md",
        "Presear Object/smart-campus-vision/app.py",
        "Presear Object/smart-campus-vision/models/yolo26m/model.xml",
    ]
    assert count == 3
    assert {"My Github details.txt", "notes.txt", "secrets.toml"} <= set(held_back)
