from typer.testing import CliRunner

from pixelrig import __version__
from pixelrig.cli import app

runner = CliRunner()


def test_help_works():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "pixelrig" in result.output.lower()


def test_version_shows_the_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output
