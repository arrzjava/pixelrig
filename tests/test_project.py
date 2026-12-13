"""Project core: init, validate, vary, export and the linter on a single render."""

import json

import pytest
from conftest import replace_in_file
from typer.testing import CliRunner

from pixelrig.cli import app
from pixelrig.lint import check, check_part, check_pose, report_text
from pixelrig.loader import FormatError, error_messages
from pixelrig.project import create_variation, export, init_project, validate

runner = CliRunner()
TEMPLATE_CHARACTERS = ["base.toml", "base_left.toml", "base_side.toml"]
SIDE_ANIMATIONS = [(c, a) for c in ("base_left", "base_side") for a in ("attack_side", "idle_side", "walk_side")]


@pytest.fixture
def game(tmp_path):
    folder = tmp_path / "game"
    init_project(folder)
    return folder


# init_project -----------------------------------------------------------------


def test_init_project_creates_the_files(tmp_path):
    created = init_project(tmp_path / "game")
    relative = {f.relative_to(tmp_path / "game").as_posix() for f in created}
    assert {
        "project.toml",
        "lint.toml",
        "rigs/humanoid.toml",
        "characters/base.toml",
        "poses/idle.toml",
        "anims/idle.toml",
        "anims/walk.toml",
        "parts/forearm_l.toml",
    } <= relative
    assert all(f.is_file() for f in created)


def test_new_project_passes_check_with_no_error_or_warning(game):
    report = check(game)
    assert report.errors == []
    assert report.problems == []
    assert report.leftovers == []
    assert {p.severity for p in report.accepted} == {"warning"}
    assert sorted(report.animations) == sorted([("base", "idle"), ("base", "walk"), *SIDE_ANIMATIONS])


def test_init_project_never_overwrites(tmp_path):
    (tmp_path / "project.toml").write_text("my file", encoding="utf-8")
    with pytest.raises(FormatError) as error:
        init_project(tmp_path)
    assert "project.toml" in str(error.value)
    assert (tmp_path / "project.toml").read_text(encoding="utf-8") == "my file"
    assert not (tmp_path / "parts").exists()  # nothing is left half written


# validate ----------------------------------------------------------------------


def test_validating_a_good_project_has_no_errors(game):
    result = validate(game)
    assert result.errors == []
    assert "project.toml" in result.checked
    assert "anims/walk.toml" in result.checked


def test_validate_gathers_errors_from_several_files(game):
    replace_in_file(game / "parts" / "head.toml", '"..HHHHHH..",', '"..HHHHHH.",')
    replace_in_file(game / "anims" / "walk.toml", "fps = 10", "fps = 0")
    replace_in_file(game / "poses" / "idle.toml", "[bones]", "[bones]\ntail = 3")
    replace_in_file(game / "lint.toml", 'check = "size"\ncharacter = "base_left"',
                    'check = "shiny"\ncharacter = "base_left"')
    text = "\n".join(validate(game).errors)
    assert "parts/head.toml:" in text
    assert "anims/walk.toml:" in text
    assert "poses/idle.toml:" in text
    assert "lint.toml:" in text


def test_validate_does_not_repeat_the_error_of_a_part_used_by_a_character(game):
    replace_in_file(game / "parts" / "head.toml", '"..HHHHHH..",', '"..HHHHHH.",')
    errors = validate(game).errors
    assert len(errors) == len(set(errors)) == 1


def test_validate_stops_at_an_invalid_project_toml(game):
    replace_in_file(game / "project.toml", 'outline = "selective"', 'outline = "pink"')
    errors = validate(game).errors
    assert len(errors) == 1 and "project.toml:" in errors[0]


def test_validate_ignores_animation_and_pose_of_another_rig(game):
    (game / "rigs" / "ball.toml").write_text(
        '[[bone]]\nname = "body"\nparent = ""\nposition = [16, 20]\n', encoding="utf-8"
    )
    (game / "anims" / "bounce.toml").write_text(
        '[animation]\nframes = 2\nfps = 4\npose = "ball"\n[[key]]\nframe = 1\npos = { body = [0, -1] }\n',
        encoding="utf-8",
    )
    (game / "poses" / "ball.toml").write_text("[bones]\nbody = 0\n", encoding="utf-8")
    assert validate(game).errors == []


def test_validate_reports_a_pose_the_animation_asks_for_and_does_not_exist(game):
    replace_in_file(game / "anims" / "walk.toml", 'name = "walk"', 'name = "walk"\npose = "sitting"')
    errors = validate(game).errors
    assert any("sitting" in e for e in errors)


def test_validating_a_folder_without_a_project(tmp_path):
    errors = validate(tmp_path).errors
    assert len(errors) == 1 and "project.toml" in errors[0]


# create_variation --------------------------------------------------------------


def test_variation_swaps_the_colors_and_keeps_the_rest(game):
    file = create_variation(game, "base", {"cloth": "pants"}, "enemy")
    assert file == game / "characters" / "enemy.toml"
    text = file.read_text(encoding="utf-8")
    assert 'name = "enemy"' in text and 'cloth = "pants"' in text
    assert check(game, "enemy", "idle").errors == []
    assert validate(game).errors == []


def test_variation_does_not_overwrite(game):
    before = (game / "characters" / "base.toml").read_bytes()
    with pytest.raises(FormatError, match="already exists"):
        create_variation(game, "base", {"cloth": "pants"}, "base")
    assert (game / "characters" / "base.toml").read_bytes() == before


@pytest.mark.parametrize(
    "colors, name, excerpt",
    [
        ({"cloth": "gold"}, "enemy", "gold"),
        ({}, "enemy", "colors"),
        ({"cloth": "pants"}, "../outside", "name"),
    ],
)
def test_variation_refuses_an_invalid_request(game, colors, name, excerpt):
    with pytest.raises(FormatError, match=excerpt):
        create_variation(game, "base", colors, name)
    assert sorted(f.name for f in (game / "characters").iterdir()) == TEMPLATE_CHARACTERS


# export ------------------------------------------------------------------------


def test_export_writes_spritesheet_and_json_to_the_destination(game, tmp_path):
    destination = tmp_path / "dest"
    destination.mkdir()
    (destination / "main.lua").write_text("my game", encoding="utf-8")
    files = export(game, destination)
    combinations = [("base", "idle"), ("base", "walk"), *SIDE_ANIMATIONS]
    names = [f"{c}_{a}.{ext}" for c, a in combinations for ext in ("json", "png")]
    assert sorted(f.name for f in files) == sorted(names)
    assert sorted(f.name for f in destination.iterdir()) == sorted([f.name for f in files] + ["main.lua"])
    assert (destination / "main.lua").read_text(encoding="utf-8") == "my game"
    data = json.loads((destination / "base_walk.json").read_text(encoding="utf-8"))
    assert data["spritesheet"] == "base_walk.png" and data["frames"] == 6


def test_export_a_single_animation(game, tmp_path):
    files = export(game, tmp_path / "dest", "base", "idle")
    assert sorted(f.name for f in files) == ["base_idle.json", "base_idle.png"]


def test_export_to_another_target_is_not_there_yet(game, tmp_path):
    with pytest.raises(FormatError, match="no export for it yet"):
        export(game, tmp_path / "dest", target="godot")
    assert not (tmp_path / "dest").exists()


# linter on a single render -----------------------------------------------------


def test_check_part_runs_only_what_makes_sense(game):
    report = check_part(game, "head")
    assert report.problems == []
    missing = {check for check, _ in report.not_run}
    assert {"loop", "flicker", "silhouette", "sheet", "size", "bounds", "proportions"} == missing


def test_check_pose_runs_the_single_frame_ones(game):
    report = check_pose(game, "base", "idle")
    assert report.problems == []
    missing = {check for check, _ in report.not_run}
    assert {"loop", "flicker", "silhouette", "sheet", "proportions"} == missing
    assert "passed: palette, size, orphans, outline, bounds" in report_text(report)


def test_check_pose_reports_orphan_pixels(game):
    (game / "parts" / "head.toml").write_text(
        '[part]\nname = "head"\nsize = [5, 3]\npivot = [2, 2]\n'
        '[legend]\nS = "skin"\nH = "hair"\n[shape]\ngrid = ["HSHSH", "SSSSS", "SSSSS"]\n',
        encoding="utf-8",
    )
    report = check_pose(game, "base")
    assert any(p.check == "orphans" and p.part == "head" for p in report.problems)


# error messages and CLI ---------------------------------------------------------


def test_error_messages_without_a_traceback():
    assert error_messages(FormatError(["a:1: x", "b:2: y"])) == ["a:1: x", "b:2: y"]
    assert error_messages(FileNotFoundError(2, "gone", "c.txt")) == ["c.txt: gone"]
    try:
        {}["x"]
    except KeyError as error:
        (message,) = error_messages(error)
    assert "internal pixelrig error" in message and "test_project.py:" in message


def test_cli_init_validate_vary_export(tmp_path):
    folder = str(tmp_path / "game")
    assert runner.invoke(app, ["init", folder]).exit_code == 0
    assert runner.invoke(app, ["init", folder]).exit_code == 1
    ok = runner.invoke(app, ["validate", "-p", folder])
    assert ok.exit_code == 0 and "0 errors" in ok.output
    done = runner.invoke(app, ["vary", "base", "--colors", "cloth=pants", "--name", "enemy", "-p", folder])
    assert done.exit_code == 0 and "enemy.toml" in done.output
    bad = runner.invoke(app, ["vary", "base", "--colors", "cloth", "--name", "other", "-p", folder])
    assert bad.exit_code == 1 and "material=material" in bad.output
    out = runner.invoke(app, ["export", "--dest", str(tmp_path / "dest"), "-p", folder])
    assert out.exit_code == 0 and "enemy_walk.png" in out.output
    replace_in_file(tmp_path / "game" / "anims" / "walk.toml", "fps = 10", "fps = 0")
    failure = runner.invoke(app, ["validate", "-p", folder])
    assert failure.exit_code == 1 and "anims/walk.toml:" in failure.output
