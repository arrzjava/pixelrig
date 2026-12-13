from pathlib import Path

import pytest
from PIL import Image
from typer.testing import CliRunner

from pixelrig.cli import app
from pixelrig.loader import (
    FormatError,
    load_character,
    load_pose,
    load_project,
    load_rig,
)
from pixelrig.rig import generate_character, parse_bones

from conftest import replace_in_file

runner = CliRunner()


def line_of(file: Path, excerpt: str) -> int:
    for i, text in enumerate(file.read_text(encoding="utf-8").splitlines()):
        if excerpt in text:
            return i + 1
    raise AssertionError(f"{excerpt!r} is not in {file}")


def _rig(project_dir):
    return project_dir / "rigs" / "humanoid.toml"


# --------------------------------------------------------------------------
# rig
# --------------------------------------------------------------------------


def test_loads_the_example_rig(project_dir):
    rig = load_rig(_rig(project_dir))
    assert rig.root == "hips"
    assert len(rig.bones) == 9
    assert rig.bones["head"].parent == "torso" and rig.bones["head"].position == (0, -8)
    assert rig.bones["arm_l"].z < 0
    assert rig.bones["head"].inherits_rotation is False  # only the head does not turn with the torso
    assert all(b.inherits_rotation for n, b in rig.bones.items() if n != "head")
    # every parent comes before its children
    position = {name: i for i, name in enumerate(rig.order)}
    assert set(position) == set(rig.bones)
    for bone in rig.bones.values():
        if bone.parent:
            assert position[bone.parent] < position[bone.name]


def test_rig_with_a_missing_parent(project_dir):
    file = _rig(project_dir)
    replace_in_file(file, 'name = "head"\nparent = "torso"', 'name = "head"\nparent = "neck"')
    with pytest.raises(FormatError) as error:
        load_rig(file)
    message = str(error.value)
    assert f"humanoid.toml:{line_of(file, 'parent = \"neck\"')}:" in message
    assert "parent 'neck' of 'head' does not exist, expected one of:" in message


def test_rig_with_two_root_bones(project_dir):
    file = _rig(project_dir)
    replace_in_file(file, 'name = "torso"\nparent = "hips"', 'name = "torso"\nparent = ""')
    with pytest.raises(FormatError, match=r"more than one root bone \(hips, torso\)"):
        load_rig(file)


def test_rig_with_a_parent_cycle(project_dir):
    file = _rig(project_dir)
    replace_in_file(file, 'name = "arm_l"\nparent = "torso"', 'name = "arm_l"\nparent = "forearm_l"')
    with pytest.raises(FormatError) as error:
        load_rig(file)
    assert "bone 'arm_l' does not reach the root 'hips' (parent cycle)" in str(error.value)


def test_rig_with_a_repeated_name(project_dir):
    file = _rig(project_dir)
    replace_in_file(file, 'name = "leg_l"', 'name = "leg_r"')
    with pytest.raises(FormatError) as error:
        load_rig(file)
    first = line_of(file, 'name = "leg_r"')
    assert "repeated bone 'leg_r'" in str(error.value)
    assert f"line {first})" in str(error.value)


def test_rig_requires_position_in_whole_pixels(project_dir):
    file = _rig(project_dir)
    replace_in_file(file, "position = [0, -8]", "position = [0.5, -8]")
    with pytest.raises(FormatError) as error:
        load_rig(file)
    assert f"humanoid.toml:{line_of(file, 'position = [0.5, -8]')}:" in str(error.value)
    assert "expected [x, y] with integers (whole pixels)" in str(error.value)


def test_rig_inherits_rotation_must_be_boolean(project_dir):
    file = _rig(project_dir)
    replace_in_file(file, "inherits_rotation = false ", 'inherits_rotation = "no" ')
    with pytest.raises(FormatError) as error:
        load_rig(file)
    assert f"humanoid.toml:{line_of(file, 'inherits_rotation = \"no\"')}:" in str(error.value)
    assert "invalid inherits_rotation = 'no' in 'head', expected true or false" in str(error.value)


def test_rig_without_bones(project_dir):
    file = project_dir / "rigs" / "empty.toml"
    file.write_text("[rig]\nname = 'x'\n", encoding="utf-8")
    with pytest.raises(FormatError, match="at least one \\[\\[bone\\]\\] is required"):
        load_rig(file)


# --------------------------------------------------------------------------
# character and pose
# --------------------------------------------------------------------------


def test_loads_the_example_character(project_dir):
    project = load_project(project_dir / "project.toml")
    character = load_character(project_dir, "hero", project)
    assert character.name == "hero" and character.rig.name == "humanoid"
    assert set(character.parts) == set(character.rig.bones)
    assert character.parts["arm_r"] is character.parts["arm_l"]  # same file, same part
    assert character.colors == {}


def _character_with_error(project_dir, old, new):
    file = project_dir / "characters" / "hero.toml"
    replace_in_file(file, old, new)
    project = load_project(project_dir / "project.toml")
    with pytest.raises(FormatError) as error:
        load_character(project_dir, "hero", project)
    return file, str(error.value)


def test_character_with_a_bone_outside_the_rig(project_dir):
    file, message = _character_with_error(project_dir, 'head = "head"', 'neck = "head"')
    assert f"hero.toml:{line_of(file, 'neck')}:" in message
    assert "bone 'neck' is not in the rig 'humanoid', expected one of:" in message


def test_character_with_a_missing_part(project_dir):
    file, message = _character_with_error(project_dir, 'torso = "torso_tunic"', 'torso = "torso_x"')
    assert f"hero.toml:{line_of(file, 'torso_x')}:" in message
    assert "part 'torso_x' of bone 'torso' not found" in message
    assert "parts/torso_x.toml" in message


def test_character_with_a_missing_rig(project_dir):
    _, message = _character_with_error(project_dir, 'rig = "humanoid"', 'rig = "skeleton"')
    assert "rig 'skeleton' not found" in message and "rigs/skeleton.toml" in message


def test_error_inside_the_part_shows_up_with_the_part_file(project_dir):
    replace_in_file(project_dir / "parts" / "arm.toml", 'C = "cloth"', 'C = "paint"')
    project = load_project(project_dir / "project.toml")
    with pytest.raises(FormatError) as error:
        load_character(project_dir, "hero", project)
    assert "arm.toml:" in str(error.value) and "'paint'" in str(error.value)


def test_character_with_a_color_outside_the_palette(project_dir):
    file, message = _character_with_error(project_dir, "[colors] ", '[colors]\ncloth = "gold"\n#')
    assert f"hero.toml:{line_of(file, 'cloth = \"gold\"')}:" in message
    assert "colors: invalid cloth = 'gold'" in message


def test_idle_pose_has_no_angles(project_dir):
    rig = load_rig(_rig(project_dir))
    assert load_pose(project_dir, "idle", rig) == {}


def test_pose_with_angles(project_dir):
    rig = load_rig(_rig(project_dir))
    (project_dir / "poses" / "bent.toml").write_text("[bones]\ntorso = 15\nhead = -7.5\n", encoding="utf-8")
    assert load_pose(project_dir, "bent", rig) == {"torso": 15.0, "head": -7.5}


def test_missing_pose(project_dir):
    rig = load_rig(_rig(project_dir))
    with pytest.raises(FormatError, match="pose 'running' not found, expected the file poses/running.toml"):
        load_pose(project_dir, "running", rig)


def test_pose_with_an_unknown_bone_or_invalid_value(project_dir):
    rig = load_rig(_rig(project_dir))
    file = project_dir / "poses" / "bad.toml"
    file.write_text('[bones]\nelbow = 10\ntorso = "a lot"\n', encoding="utf-8")
    with pytest.raises(FormatError) as error:
        load_pose(project_dir, "bad", rig)
    message = str(error.value)
    assert "bad.toml:2:" in message and "bone 'elbow' is not in the rig 'humanoid'" in message
    assert "bad.toml:3:" in message and "expected a number in degrees" in message


# --------------------------------------------------------------------------
# --bone and file generation
# --------------------------------------------------------------------------


def test_parse_bones():
    assert parse_bones(["torso=20", "arm_r=-30.5"]) == {"torso": 20.0, "arm_r": -30.5}
    assert parse_bones([]) == {}


@pytest.mark.parametrize(
    "item, expected",
    [("torso", "expected bone=degrees, e.g. torso=20"), ("=20", "expected bone=degrees"), ("torso=high", "'high' is not a number")],
)
def test_parse_bones_with_an_error(item, expected):
    with pytest.raises(FormatError, match=expected):
        parse_bones([item])


def test_parse_bones_checks_the_name_in_the_rig(project_dir):
    rig = load_rig(_rig(project_dir))
    with pytest.raises(FormatError, match="bone 'elbow' is not in the rig 'humanoid'"):
        parse_bones(["elbow=10"], rig)


def test_generate_character_writes_real_and_scaled_png(project_dir):
    files = generate_character(project_dir, "hero", pose="idle", bones={"torso": 20})
    assert files.png.name == "hero_idle_torso20.png"
    assert files.png_scaled.name == "hero_idle_torso20_8x.png"
    real = Image.open(files.png)
    assert real.size == (32, 32) and real.mode == "RGBA"  # base_size, with the outline inside
    assert Image.open(files.png_scaled).size == (256, 256)
    assert files.pose == {"torso": 20.0}
    assert files.ascii.splitlines()[-1].startswith("legend: S=skin, H=hair")


def test_cli_render_character_with_bones(project_dir):
    result = runner.invoke(
        app, ["render", "character", "hero", "--bone", "torso=20", "-b", "arm_r=-30", "-p", str(project_dir)]
    )
    assert result.exit_code == 0, result.output
    assert "Angles: torso=20, arm_r=-30" in result.output
    assert (project_dir / "output" / "hero_idle_arm_r-30_torso20.png").is_file()


def test_cli_render_character_without_bones_uses_the_pose(project_dir):
    result = runner.invoke(app, ["render", "character", "hero", "--pose", "idle", "-p", str(project_dir)])
    assert result.exit_code == 0, result.output
    assert "Angles: none (all at 0)" in result.output
    assert (project_dir / "output" / "hero_idle.png").is_file()


def test_cli_invalid_bone_exits_with_a_clear_error(project_dir):
    result = runner.invoke(app, ["render", "character", "hero", "--bone", "torso", "-p", str(project_dir)])
    assert result.exit_code == 1
    assert "expected bone=degrees, e.g. torso=20" in result.output

    result = runner.invoke(app, ["render", "character", "hero", "--bone", "elbow=5", "-p", str(project_dir)])
    assert result.exit_code == 1
    assert "bone 'elbow' is not in the rig 'humanoid'" in result.output
