import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "hero"


@pytest.fixture
def project_dir(tmp_path: Path) -> Path:
    """Copy of the example project, so the test can change the files at will."""
    destination = tmp_path / "hero"
    shutil.copytree(EXAMPLE, destination, ignore=shutil.ignore_patterns("output"))
    return destination


def replace_in_file(file: Path, old: str, new: str) -> None:
    text = file.read_text(encoding="utf-8")
    assert old in text, f"{old!r} is not in {file}"
    file.write_text(text.replace(old, new), encoding="utf-8")
