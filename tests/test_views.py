"""Views and directions: occlusion leftovers, mirror, animation per rig and proportions."""

import numpy as np
import pytest
from conftest import replace_in_file

from pixelrig.anim import render_animation
from pixelrig.lint import check, check_pose
from pixelrig.loader import FormatError
from pixelrig.project import create_variation, init_project, validate
from pixelrig.rig import render_pose


@pytest.fixture
def game(tmp_path):
    folder = tmp_path / "game"
    init_project(folder)
    return folder


def part(folder, name, grid, pivot=(0, 0)):
    (folder / "parts" / f"{name}.toml").write_text(
        f'[part]\nname = "{name}"\nsize = [{len(grid[0])}, {len(grid)}]\npivot = [{pivot[0]}, {pivot[1]}]\n'
        '[legend]\nS = "skin"\nH = "hair"\nC = "cloth"\nE = "eye"\n[shape]\ngrid = ['
        + ", ".join(f'"{row}"' for row in grid)
        + "]\n",
        encoding="utf-8",
    )


def pair(folder, front_z=2, offset=(0, 0)):
    """Two bones at the same place: 'back' and, on top, 'front'."""
    (folder / "rigs" / "pair.toml").write_text(
        '[[bone]]\nname = "back"\nparent = ""\nposition = [10, 10]\nz = 1\n'
        f'[[bone]]\nname = "front"\nparent = "back"\nposition = [{offset[0]}, {offset[1]}]\nz = {front_z}\n',
        encoding="utf-8",
    )
    (folder / "characters" / "pair.toml").write_text(
        '[character]\nname = "pair"\nrig = "pair"\n[parts]\nback = "back"\nfront = "front"\n',
        encoding="utf-8",
    )


def material(folder, character, x, y):
    project, *_, assembly, _ = render_pose(folder, character)
    return list(project.palette)[assembly.materials.mat[y, x] - 1]


# occlusion leftovers ---------------------------------------------------------


def test_occlusion_leftover_takes_the_neighbouring_material(game):
    pair(game, offset=(1, 0))  # the front covers from the second column on: C and H are left alone
    part(game, "back", ["CSSS", "HHHH"])
    part(game, "front", ["SSS", "CCC"])
    assert material(game, "pair", 10, 10) == "cloth"  # this C never had a pair: stays as drawn
    assert material(game, "pair", 10, 11) != "hair"  # the H lost its pairs: occlusion leftover


def test_base_with_the_torso_rotated_has_no_isolated_pixel(game):
    problems = check_pose(game, "base", "idle", {"torso": 20}).problems
    assert [p for p in problems if p.check == "orphans"] == []


# mirror ----------------------------------------------------------------------


def mirror(folder, name="base_other_side", source="base", extra=""):
    (folder / "characters" / f"{name}.toml").write_text(
        f'[character]\nname = "{name}"\nmirror_of = "{source}"\n{extra}', encoding="utf-8"
    )
    return name


def render(folder, character, bones=None):
    *_, assembly, done = render_pose(folder, character, "idle", bones)
    return assembly, done


def test_mirror_flips_the_shape_and_the_light_stays_on_the_left(game):
    block = ["SSSSS"] * 5
    pair(game, offset=(0, 0))
    part(game, "back", block)
    part(game, "front", ["S"])
    mirror(game, "pair_l", "pair")
    _, right = render(game, "pair")
    _, left = render(game, "pair_l")
    np.testing.assert_array_equal(left.mat, right.mat[:, ::-1])
    columns = np.nonzero(left.mat.any(axis=0))[0]
    light, dark = left.tones[12, columns[0]], left.tones[12, columns[-1]]
    assert (light, dark) == (2, 0)  # light on the left, shadow on the right, as in the original
    assert not np.array_equal(left.tones, right.tones[:, ::-1])


@pytest.mark.parametrize("bones", [None, {"torso": 20, "arm_r": -40}])
def test_mirrored_character_has_the_mirrored_silhouette(game, bones):
    mirror(game)
    a_r, right = render(game, "base", bones)
    a_l, left = render(game, "base_other_side", bones)
    np.testing.assert_array_equal(left.mat > 0, right.mat[:, ::-1] > 0)
    for bone, (x, y) in a_r.anchors.items():
        assert a_l.anchors[bone] == (31 - x, y)
        assert a_l.transforms[bone].angle == -a_r.transforms[bone].angle
        np.testing.assert_array_equal(a_l.masks[bone], a_r.masks[bone][:, ::-1])


def test_mirror_passes_check_and_accepts_colors(game):
    mirror(game, extra='[colors]\ncloth = "pants"\n')
    assert check(game, "base_other_side", "idle").errors == []
    assert validate(game).errors == []
    assert material(game, "base_other_side", 16, 17) != material(game, "base", 15, 17)


@pytest.mark.parametrize(
    "content, excerpt",
    [
        ('mirror_of = "nobody"\n', "nobody"),
        ('mirror_of = "base"\nrig = "humanoid"\n', "rig"),
        ('mirror_of = "base"\n[parts]\ntorso = "arm"\n', "parts"),
        ('mirror_of = "x"\n', "mirror of a mirror"),
    ],
)
def test_invalid_mirror(game, content, excerpt):
    mirror(game, "x")
    (game / "characters" / "y.toml").write_text(f'[character]\nname = "y"\n{content}', encoding="utf-8")
    with pytest.raises(FormatError, match=excerpt) as error:
        render_pose(game, "y")
    assert "characters/y.toml:" in str(error.value)


def test_variation_of_a_mirror_is_still_a_mirror(game):
    mirror(game)
    file = create_variation(game, "base_other_side", {"cloth": "pants"}, "enemy")
    text = file.read_text(encoding="utf-8")
    assert 'mirror_of = "base"' in text and "[parts]" not in text
    assert render(game, "enemy")[1].mat.any()


# animation of a single rig ----------------------------------------------------


def test_animation_with_a_rig_only_applies_to_it(game):
    (game / "rigs" / "other.toml").write_text(
        (game / "rigs" / "humanoid.toml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    (game / "characters" / "same.toml").write_text(
        (game / "characters" / "base.toml").read_text(encoding="utf-8").replace('rig = "humanoid"', 'rig = "other"'),
        encoding="utf-8",
    )
    report = check(game, animation="idle")
    assert ("same", "idle") not in report.animations
    assert any("same/idle" in line for line in report.skipped)
    with pytest.raises(FormatError, match="rig 'humanoid'"):
        render_animation(game, "same", "idle")
    assert validate(game).errors == []


def test_animation_of_a_rig_that_does_not_exist(game):
    replace_in_file(game / "anims" / "idle.toml", 'rig = "humanoid"', 'rig = "octopus"')
    errors = validate(game).errors
    assert len(errors) == 1 and "anims/idle.toml:" in errors[0] and "octopus" in errors[0]


# proportions between views ----------------------------------------------------


def view(folder, name="base_copy", swap=None):
    text = (folder / "characters" / "base.toml").read_text(encoding="utf-8")
    text = text.replace('name = "base"', f'name = "{name}"\nview_of = "base"')
    if swap:
        text = text.replace(*swap)
    (folder / "characters" / f"{name}.toml").write_text(text, encoding="utf-8")


def proportions(folder, character="base_copy"):
    return [p for p in check(folder, character, "idle").problems if p.check == "proportions"]


def test_equal_proportions_pass(game):
    view(game)
    assert proportions(game) == []


def test_proportions_reports_each_different_part_once(game):
    part(game, "bighead", ["SSSS"] * 12, pivot=(2, 11))
    part(game, "bigleg", ["SS"] * 3)
    view(game, swap=('head = "head"', 'head = "bighead"'))
    for bone in ("leg_r", "leg_l"):  # the leg height is that of both together
        replace_in_file(game / "characters" / "base_copy.toml", f'{bone} = "leg"', f'{bone} = "bigleg"')
    found = [p for p in check(game, "base_copy").problems if p.check == "proportions"]
    assert sorted(p.part[:3] for p in found) == ["hea", "leg"]  # once, not once per animation
    assert all(p.severity == "warning" for p in found)
    assert "12" in next(p for p in found if p.part == "head").message
    assert [p.check for p in check_pose(game, "base_copy").problems if p.check == "proportions"]


def test_proportions_does_not_run_without_view_of_and_applies_to_the_mirror(game):
    assert any(c == "proportions" for c, _ in check(game, "base", "idle").not_run)
    view(game)
    mirror(game, source="base_copy")
    assert not any(c == "proportions" for c, _ in check(game, "base_other_side", "idle").not_run)


def test_view_of_a_character_that_does_not_exist(game):
    view(game)
    replace_in_file(game / "characters" / "base_copy.toml", 'view_of = "base"', 'view_of = "nobody"')
    assert any("nobody" in e for e in validate(game).errors)
