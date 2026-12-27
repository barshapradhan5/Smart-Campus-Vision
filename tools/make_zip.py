"""Packs the whole project folder for another laptop.

Left out on purpose:
  .venv, cache       tied to this computer; setup.bat makes new ones
  data               training photos and downloads, not needed to run the app
  *github details*   may hold a secret access token
"""

import re
import sys
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
SKIP_FOLDERS = {".venv", "cache", "data", "__pycache__", ".pytest_cache", ".ruff_cache", "runs"}
SECRET = re.compile(rb"(gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}")


def wanted(path: Path, top: Path) -> bool:
    if (
        SKIP_FOLDERS & set(path.relative_to(top).parts)
        or path.suffix in {".zip", ".pyc"}
        or path.name == "kernel.errors.txt"
    ):
        return False
    if "github details" in path.name.lower() or path.name == "secrets.toml":
        return False
    return not (path.stat().st_size < 1_000_000 and SECRET.search(path.read_bytes()))


def pack(top: Path, target: Path) -> tuple[int, list[str]]:
    """Returns how many files went in, and which files were held back because they may be private."""
    count, held_back = 0, []
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(p for p in top.rglob("*") if p.is_file()):
            if wanted(path, top):
                archive.write(path, Path(top.name) / path.relative_to(top))
                count += 1
            elif not SKIP_FOLDERS & set(path.relative_to(top).parts):
                held_back.append(path.name)
    return count, held_back


if __name__ == "__main__":
    folder = PROJECT.parent if len(sys.argv) < 2 else Path(sys.argv[1])
    output = folder.parent / f"{folder.name}.zip"
    files, private = pack(folder, output)
    print(f"Packed {files} files into {output} ({output.stat().st_size / 1e6:.0f} MB)")
    if private:
        print("Left out, because they may be private or are not needed:", ", ".join(private))
