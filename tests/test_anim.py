"""Phase 3: animation loader, keyframe engine, darkening and export."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from typer.testing import CliRunner

from conftest import replace_in_file
from pixelrig.anim import (
    animation_states,
    ease,
    generate_animation,
    loop_jump,
    render_animation,
    round_symmetric,
)
from pixelrig.cli import app
from pixelrig.export import PREVIEW_BACKGROUND
from pixelrig.loader import FormatError, load_animation, load_character, load_project
from pixelrig.render import finalize, material_ids
from pixelrig.rig import assemble_character, forward_kinematics

ANIMATIONS = ("idle", "walk")


def _load(folder):
    project = load_project(folder / "project.toml")
    return project, load_character(folder, "hero", project)


def _anim(folder: Path, keys: str, frames=5, loop=False, interpolation="linear") -> None:
    (folder / "anims" / "test.toml").write_text(
        f'[animation]\nname = "test"\nframes = {frames}\nfps = 10\n'
        f'loop = {str(loop).lower()}\ninterpolation = "{interpolation}"\n\n{keys}',
        encoding="utf-8",
    )


def _states(folder):
    _, character = _load(folder)
    animation = load_animation(folder, "test", character.rig)
    return animation_states(animation, folder, character.rig)


def _torso_x(states):
    return [s.offsets.get("torso", (0, 0))[0] for s in states]


# --------------------------------------------------------------------------
# loader
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name, frames, fps", [("idle", 4, 4), ("walk", 6, 10)])
def test_example_animations_load(project_dir, name, frames, fps):
    _, character = _load(project_dir)
    animation = load_animation(project_dir, name, character.rig)
    assert (animation.frames, animation.fps, animation.loop) == (frames, fps, True)


def test_implicit_key_at_frame_zero(project_dir):
    _anim(project_dir, "[[key]]\nframe = 2\npos = { torso = [2, 0] }\n")
    _, character = _load(project_dir)
    animation = load_animation(project_dir, "test", character.rig)
    assert [k.frame for k in animation.keys] == [0, 2]


@pytest.mark.parametrize(
    "key, line, excerpt",
    [
        ("[[key]]\nframe = 9\n", 9, "expected an integer from 0 to 4"),
        ("[[key]]\nframe = 1\n[[key]]\nframe = 1\n", 11, "there is already a key at frame 1"),
        ("[[key]]\nframe = 0\nbones = { wing = 10 }\n", 10, "bone 'wing' is not in the rig"),
        ("[[key]]\nframe = 0\npos = { torso = 3 }\n", 10, "expected [x, y]"),
        ('[[key]]\nframe = 0\ninterpolation = "jump"\n', 10, "interpolation = 'jump'"),
        ("[[key]]\nframe = 0\nhold = 2\n[[key]]\nframe = 2\n", 9, "expected hold <= 1"),
        ("[[key]]\nframe = 4\nhold = 1\n", 10, "expected an integer from 0 to 0"),
        ('[[key]]\nframe = 0\nswap = { torso = "missing" }\n', 10, "not found"),
        ("[[key]]\nframe = 0\nscale = 2\n", 10, "unknown field 'scale'"),
    ],
)
def test_loader_errors_have_file_and_line(project_dir, key, line, excerpt):
    _anim(project_dir, key)
    _, character = _load(project_dir)
    with pytest.raises(FormatError) as error:
        load_animation(project_dir, "test", character.rig)
    message = str(error.value)
    assert f"test.toml:{line}:" in message
    assert excerpt in message


# --------------------------------------------------------------------------
# engine
# --------------------------------------------------------------------------


@pytest.mark.parametrize("value, expected", [(0.5, 1), (-0.5, -1), (1.4, 1), (-1.4, -1), (2.5, 3), (-2.5, -3)])
def test_rounding_is_symmetric(value, expected):
    assert round_symmetric(value) == expected


@pytest.mark.parametrize("mode, half, quarter", [("linear", 0.5, 0.25), ("smooth", 0.5, 0.15625), ("step", 0.0, 0.0)])
def test_easing_curves(mode, half, quarter):
    assert (ease(0.5, mode), ease(0.25, mode)) == (half, quarter)


@pytest.mark.parametrize(
    "mode, expected", [("linear", [0, 2, 4, 6, 8]), ("smooth", [0, 1, 4, 7, 8]), ("step", [0, 0, 0, 0, 8])]
)
def test_interpolation_in_whole_pixels(project_dir, mode, expected):
    keys = "[[key]]\nframe = 0\n[[key]]\nframe = 4\npos = { torso = [8, 0] }\n"
    _anim(project_dir, keys, interpolation=mode)
    assert _torso_x(_states(project_dir)) == expected


def test_key_interpolation_applies_to_its_segment(project_dir):
    keys = '[[key]]\nframe = 0\ninterpolation = "step"\n[[key]]\nframe = 4\npos = { torso = [8, 0] }\n'
    _anim(project_dir, keys)
    assert _torso_x(_states(project_dir)) == [0, 0, 0, 0, 8]


def test_loop_interpolates_from_the_last_key_to_the_first(project_dir):
    keys = "[[key]]\nframe = 0\n[[key]]\nframe = 2\npos = { torso = [4, 0] }\n"
    _anim(project_dir, keys, frames=4, loop=True)
    assert _torso_x(_states(project_dir)) == [0, 2, 4, 2]


def test_without_loop_the_last_value_stays(project_dir):
    keys = "[[key]]\nframe = 0\n[[key]]\nframe = 2\npos = { torso = [4, 0] }\n"
    _anim(project_dir, keys, frames=4, loop=False)
    assert _torso_x(_states(project_dir)) == [0, 2, 4, 4]


def test_hold_keeps_the_values_before_moving_on(project_dir):
    keys = "[[key]]\nframe = 0\nhold = 2\n[[key]]\nframe = 4\npos = { torso = [4, 0] }\n"
    _anim(project_dir, keys)
    assert _torso_x(_states(project_dir)) == [0, 0, 0, 2, 4]


def test_angles_are_interpolated_in_whole_degrees(project_dir):
    keys = "[[key]]\nframe = 0\n[[key]]\nframe = 4\nbones = { torso = -10 }\n"
    _anim(project_dir, keys)
    assert [s.angles.get("torso", 0) for s in _states(project_dir)] == [0, -3, -5, -8, -10]


def test_z_and_swap_apply_only_until_the_next_key(project_dir):
    keys = (
        "[[key]]\nframe = 0\n"
        '[[key]]\nframe = 1\nz = { arm_r = -1 }\nswap = { forearm_r = "leg" }\n'
        "[[key]]\nframe = 3\n"
    )
    _anim(project_dir, keys)
    states = _states(project_dir)
    assert [s.z for s in states] == [{}, {"arm_r": -1}, {"arm_r": -1}, {}, {}]
    assert [s.swaps for s in states] == [{}, {"forearm_r": "leg"}, {"forearm_r": "leg"}, {}, {}]


def test_swap_draws_the_alternative_part_on_the_frame(project_dir):
    original = (project_dir / "parts" / "forearm.toml").read_text(encoding="utf-8")
    assert 'S = "skin"' in original
    (project_dir / "parts" / "forearm_glove.toml").write_text(
        original.replace('"forearm"', '"forearm_glove"').replace('S = "skin"', 'S = "metal"'), encoding="utf-8"
    )
    keys = '[[key]]\nframe = 0\n[[key]]\nframe = 1\nswap = { forearm_r = "forearm_glove" }\n'
    _anim(project_dir, keys, frames=2)
    r = render_animation(project_dir, "hero", "test")
    metal = material_ids(r.project)["metal"]
    before, after = [int((f.mat == metal).sum()) for f in r.frames]
    assert after > before


# --------------------------------------------------------------------------
# offset, z and behind the body
# --------------------------------------------------------------------------


def test_offset_carries_the_bone_and_its_children(project_dir):
    _, character = _load(project_dir)
    before = forward_kinematics(character.rig)
    after = forward_kinematics(character.rig, offsets={"torso": (1, -2)})
    for bone in ("torso", "head", "arm_r", "forearm_l"):
        x, y = before[bone].origin
        assert after[bone].origin == (x + 1, y - 2), bone
    for bone in ("hips", "leg_r"):
        assert after[bone].origin == before[bone].origin


def test_negative_z_in_the_animation_sends_the_bone_back(project_dir):
    project, character = _load(project_dir)
    front = assemble_character(character, project)
    behind = assemble_character(character, project, z={"arm_r": -1, "forearm_r": -2})
    assert not np.array_equal(front.materials.mat, behind.materials.mat)
    mask = behind.masks["arm_r"]
    assert behind.materials.behind[mask].sum() > 0
    assert not front.materials.behind[front.masks["arm_r"]].any()


def test_unknown_bone_in_z_or_swap_is_an_error(project_dir):
    project, character = _load(project_dir)
    with pytest.raises(FormatError):
        assemble_character(character, project, z={"wing": 1})
    with pytest.raises(FormatError):
        assemble_character(character, project, parts={"wing": character.parts["torso"]})


def test_pixel_behind_the_body_goes_down_one_tone(project_dir):
    project, character = _load(project_dir)
    materials = assemble_character(character, project).materials
    with_it = finalize(materials, project)
    materials.behind[:] = False
    without = finalize(materials, project)
    marked = np.pad(assemble_character(character, project).materials.behind, with_it.margin) & (with_it.mat > 0)
    assert marked.any()
    assert np.array_equal(with_it.tones[marked], np.maximum(without.tones[marked].astype(int) - 1, 0))
    assert np.array_equal(with_it.tones[~marked], without.tones[~marked])


# --------------------------------------------------------------------------
# frames of the example
# --------------------------------------------------------------------------


@pytest.mark.parametrize("name", ANIMATIONS)
def test_example_loop_closes_without_a_jump(project_dir, name):
    r = render_animation(project_dir, "hero", name)
    seam, largest = loop_jump([f.rgba for f in r.frames])
    assert 0 < seam <= largest


@pytest.mark.parametrize("name", ANIMATIONS)
def test_character_is_the_same_on_every_frame(project_dir, name):
    r = render_animation(project_dir, "hero", name)
    ids = material_ids(r.project)
    counts = {(int((f.mat == ids["eye"]).sum()), int((f.mat == ids["hair"]).sum())) for f in r.frames}
    assert len(counts) == 1
    assert counts.pop()[0] == 2


def test_idle_breathes_with_one_pixel(project_dir):
    _, character = _load(project_dir)
    states = animation_states(load_animation(project_dir, "idle", character.rig), project_dir, character.rig)
    heights = [forward_kinematics(character.rig, s.angles, s.offsets) for s in states]
    assert [t["torso"].origin[1] for t in heights] == [21, 20, 20, 21]
    assert [t["head"].origin[1] for t in heights] == [13, 13, 12, 12]


# --------------------------------------------------------------------------
# export
# --------------------------------------------------------------------------


def _palette_colors(project):
    colors = {tuple(c) for ramp in project.palette.values() for c in ramp}
    return colors | {(r * 6 // 10, g * 6 // 10, b * 6 // 10) for r, g, b in (ramp[0] for ramp in project.palette.values())}


@pytest.mark.parametrize("name", ANIMATIONS)
def test_spritesheet_matches_the_json_and_the_frames(project_dir, name):
    files = generate_animation(project_dir, "hero", name)
    data = json.loads(files.json.read_text(encoding="utf-8"))
    r = render_animation(project_dir, "hero", name)
    sheet = np.array(Image.open(files.spritesheet).convert("RGBA"))

    assert data["frame_size"] == [32, 32]
    assert (data["frames"], data["fps"], data["loop"]) == (len(r.frames), r.animation.fps, True)
    assert data["spritesheet"] == files.spritesheet.name
    assert sheet.shape == (32, data["frames"] * 32, 4)
    for i, frame in enumerate(r.frames):
        assert np.array_equal(sheet[:, i * 32 : (i + 1) * 32], frame.rgba), f"frame {i}"
    opaque = {tuple(int(v) for v in p[:3]) for p in sheet.reshape(-1, 4) if p[3]}
    assert opaque <= _palette_colors(r.project)


@pytest.mark.parametrize("name", ANIMATIONS)
def test_gif_uses_only_the_palette_and_lasts_as_long_as_the_animation(project_dir, name):
    files = generate_animation(project_dir, "hero", name)
    project = load_project(project_dir / "project.toml")
    allowed = _palette_colors(project) | {PREVIEW_BACKGROUND}
    duration = 0
    with Image.open(files.gif) as gif:
        assert gif.size == (32 * 8, 32 * 8)
        assert gif.info["loop"] == 0
        for i in range(gif.n_frames):  # Pillow merges equal neighbouring frames and adds up the duration
            gif.seek(i)
            duration += gif.info["duration"]
            assert {color for _, color in gif.convert("RGB").getcolors()} <= allowed
    assert duration == files.data["frames"] * round(1000 / files.data["fps"])


def test_strip_has_every_frame(project_dir):
    files = generate_animation(project_dir, "hero", "walk")
    with Image.open(files.strip) as strip:
        assert strip.size == (6 * 32 * 8 + 7 * 8, 32 * 8 + 30 + 2 * 8)


def test_anim_command_writes_the_four_files(project_dir, tmp_path):
    output = tmp_path / "out"
    result = CliRunner().invoke(app, ["anim", "hero", "walk", "-p", str(project_dir), "-o", str(output)])
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in output.iterdir()) == [
        "hero_walk.gif",
        "hero_walk.json",
        "hero_walk.png",
        "hero_walk_strip.png",
    ]


def test_anim_command_shows_the_error_without_a_traceback(project_dir):
    replace_in_file(project_dir / "anims" / "walk.toml", "frames = 6", "frames = 0")
    result = CliRunner().invoke(app, ["anim", "hero", "walk", "-p", str(project_dir)])
    assert result.exit_code == 1
    assert "walk.toml:" in result.output and "frames = 0" in result.output
