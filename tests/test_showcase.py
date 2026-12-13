"""The showcase project shipped with the repository stays valid."""

from conftest import ROOT
from pixelrig.lint import check
from pixelrig.project import validate

SHOWCASE = ROOT / "examples" / "showcase"


def test_showcase_validates():
    assert validate(SHOWCASE).errors == []


def test_showcase_passes_the_linter_with_its_lint_toml():
    report = check(SHOWCASE)
    assert report.errors == []
    assert report.problems == []
    assert report.leftovers == []
    assert {character for character, _ in report.animations} == {"knight", "wizard", "orc"}
    assert len(report.animations) == 9
