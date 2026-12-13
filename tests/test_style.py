"""Light per part, inner outline and frame at the base size."""

import numpy as np
import pytest

from conftest import replace_in_file
from pixelrig.anim import render_animation
from pixelrig.loader import FormatError, load_character, load_part, load_project
from pixelrig.render import (
    TONE_SHADOW,
    finalize,
    material_ids,
    part_materials,
    render_part,
    shade,
)
from pixelrig.rig import assemble_character, rotate_materials

NEIGHBOURS = ((0, -1), (-1, 0), (1, 0), (0, 1))


def _assemble(folder, pose=None, **more):
    project = load_project(folder / "project.toml")
    character = load_character(folder, "hero", project)
    return project, character, assemble_character(character, project, pose, **more)


def _visible(assembly):
    """bone -> pixels of the part that stayed on top in the assembly."""
    owner = np.full(assembly.materials.mat.shape, "", dtype=object)
    for bone, mask in assembly.masks.items():  # in draw order
        owner[mask] = bone
    return {bone: owner == bone for bone in assembly.masks}


def _touches_part_of_lower_z(z, x, y):
    height, width = z.shape
    return any(
        0 <= x + dx < width and 0 <= y + dy < height and z[y + dy, x + dx] < z[y, x]
        for dx, dy in NEIGHBOURS
        if z[y + dy, x + dx] != np.iinfo(z.dtype).max
    )


# --------------------------------------------------------------------------
# light per part
# --------------------------------------------------------------------------


@pytest.mark.parametrize("torso", [0, 20])
def test_each_part_is_shaded_by_its_own_silhouette_after_rotating(project_dir, torso):
    project, character, assembly = _assemble(project_dir, {"torso": torso})
    for bone, visible in _visible(assembly).items():
        part = character.parts[bone]
        mat = part_materials(part, project).mat
        angle = assembly.transforms[bone].angle
        if abs(angle) >= 10:
            mat, _ = rotate_materials(mat, part.pivot, angle, set())
            if bone in ("head", "torso"):  # they have details: the rotated matrix differs on them
                continue
        closed, tones = shade(mat, project)
        ys, xs = np.nonzero(assembly.masks[bone])
        my, mx = np.nonzero(closed)
        dx, dy = xs.min() - mx.min(), ys.min() - my.min()
        for y, x in zip(*np.nonzero(visible)):
            assert assembly.materials.tones[y, x] == tones[y - dy, x - dx], (bone, x, y)


@pytest.mark.parametrize("name", ["idle", "walk"])
def test_pixel_tone_only_changes_because_of_the_inner_outline(project_dir, name):
    """No pixel flickers because of the light: fixed to the part, its tone is the same on every frame."""
    r = render_animation(project_dir, "hero", name)
    seen: dict[tuple, int] = {}
    for state in r.states:
        _, _, assembly = _assemble(project_dir, state.angles, offsets=state.offsets, z=state.z)
        for bone, visible in _visible(assembly).items():
            ys, xs = np.nonzero(assembly.masks[bone])
            for y, x in zip(*np.nonzero(visible)):
                key = (bone, int(x - xs.min()), int(y - ys.min()))
                tone = int(assembly.materials.tones[y, x])
                assert seen.setdefault(key, tone) == tone, key


# --------------------------------------------------------------------------
# inner outline
# --------------------------------------------------------------------------


def test_edge_of_the_front_part_uses_the_shadow_of_its_own_material(project_dir):
    project, _, assembly = _assemble(project_dir)
    z = assembly.materials.z
    render = finalize(assembly.materials, project)
    behind = assembly.materials.behind
    marked = 0
    for y, x in zip(*np.nonzero(assembly.materials.mat)):
        expected = max(int(assembly.materials.tones[y, x]) - int(behind[y, x]), TONE_SHADOW)
        if _touches_part_of_lower_z(z, x, y):
            expected = TONE_SHADOW
            marked += 1
        assert render.tones[y, x] == expected, (x, y)
    assert marked > 0


def test_arm_stands_out_from_the_torso(project_dir):
    project, _, assembly = _assemble(project_dir)
    render = finalize(assembly.materials, project)
    visible = _visible(assembly)
    arm, torso = visible["arm_r"], visible["torso"]
    border = arm & np.roll(torso, 1, axis=1)  # arm with torso on its left
    ys, xs = np.nonzero(border)
    assert len(ys) >= 3
    for y, x in zip(ys, xs):
        assert render.tones[y, x] == TONE_SHADOW
        assert tuple(render.rgba[y, x]) != tuple(render.rgba[y, x - 1])


def test_part_alone_gets_no_inner_outline(project_dir):
    project, character, _ = _assemble(project_dir)
    raw = part_materials(character.parts["arm_r"], project)
    assert raw.z is None and raw.tones is None
    assert finalize(raw, project).margin == 1  # a part preview still has a margin


# --------------------------------------------------------------------------
# frame at the base size
# --------------------------------------------------------------------------


def test_character_frame_has_the_base_size_with_the_outline_inside(project_dir):
    project, _, assembly = _assemble(project_dir)
    render = finalize(assembly.materials, project)
    assert render.rgba.shape == (32, 32, 4)
    assert render.margin == 0
    assert (render.letters == "#").any()


def test_character_that_does_not_fit_is_an_error(project_dir):
    replace_in_file(project_dir / "rigs" / "humanoid.toml", "position = [16, 22]", "position = [16, 23]")
    with pytest.raises(FormatError) as error:
        _assemble(project_dir)
    message = str(error.value)
    assert "hero.toml:" in message and "does not fit in the 32x32 frame" in message
    assert "leg" in message and "y from 1 to 30" in message


def test_without_outline_the_figure_may_touch_the_border(project_dir):
    replace_in_file(project_dir / "rigs" / "humanoid.toml", "position = [16, 22]", "position = [16, 23]")
    replace_in_file(project_dir / "project.toml", 'outline = "selective"', 'outline = "none"')
    _, _, assembly = _assemble(project_dir)
    assert assembly.materials.mat[31].any()


def test_animation_frame_that_does_not_fit_points_at_the_key_and_the_frame(project_dir):
    (project_dir / "anims" / "jump.toml").write_text(
        '[animation]\nname = "jump"\nframes = 2\nfps = 10\nloop = false\ninterpolation = "step"\n\n'
        "[[key]]\nframe = 1\npos = { hips = [0, -20] }\n",
        encoding="utf-8",
    )
    with pytest.raises(FormatError) as error:
        render_animation(project_dir, "hero", "jump")
    message = str(error.value)
    assert "jump.toml:8: frame 1:" in message and "does not fit" in message


# --------------------------------------------------------------------------
# lowercase letter: tone locked in shadow
# --------------------------------------------------------------------------


def _head_with_locked_forehead(folder):
    file = folder / "parts" / "head.toml"
    replace_in_file(file, 'S = "skin"', 'S = "skin"\ns = "skin"')
    replace_in_file(file, '"HSSSSSSSSH"', '"HSssSSSSSH"')


@pytest.mark.parametrize("torso", [0, 20])
def test_lowercase_letter_locks_the_tone_in_shadow(project_dir, torso):
    file = project_dir / "parts" / "arm.toml"
    replace_in_file(file, 'C = "cloth"', 'c = "cloth"')
    replace_in_file(file, '".C."', '".c."')
    replace_in_file(file, '"CCC"', '"ccc"')
    project, _, assembly = _assemble(project_dir, {"arm_r": torso})
    render = finalize(assembly.materials, project)
    visible = _visible(assembly)["arm_r"]
    assert visible.any()
    assert (render.tones[visible] == TONE_SHADOW).all()


def test_lowercase_also_applies_to_the_part_preview(project_dir):
    _head_with_locked_forehead(project_dir)
    project = load_project(project_dir / "project.toml")
    part = load_part(project_dir / "parts" / "head.toml", project)
    render = render_part(part, project)
    m = render.margin
    assert [int(render.tones[4 + m, x + m]) for x in (2, 3)] == [TONE_SHADOW, TONE_SHADOW]
    assert render.tones[4 + m, 4 + m] != TONE_SHADOW


def test_neck_revealed_in_idle_stays_in_shadow(project_dir):
    r = render_animation(project_dir, "hero", "idle")
    frame = r.frames[3]
    skin = material_ids(r.project)["skin"]
    assert frame.mat[12, 13] == skin
    assert frame.tones[12, 13] == TONE_SHADOW
