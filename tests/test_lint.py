"""Phase 4: linter, lint.toml, approve and review."""

import re
from dataclasses import replace

import numpy as np
import pytest

from conftest import replace_in_file
from pixelrig import lint
from pixelrig.anim import render_animation
from pixelrig.loader import FormatError


def _frames(folder, name="idle"):
    r = render_animation(folder, "hero", name)
    return r, lint.frames_of(r)


def _copy(frame):
    return replace(
        frame,
        rgba=frame.rgba.copy(),
        mat=frame.mat.copy(),
        tones=frame.tones.copy(),
        masks={b: m.copy() for b, m in frame.masks.items()},
    )


# palette ------------------------------------------------------------------


def test_palette_accepts_the_example(project_dir):
    r, frames = _frames(project_dir)
    assert lint.check_palette(frames, lint.allowed_colors(r.project)) == []


def test_palette_points_at_frame_part_and_coordinate(project_dir):
    r, frames = _frames(project_dir)
    frames[2] = _copy(frames[2])
    frames[2].rgba[7, 14] = (255, 0, 255, 255)
    [p] = lint.check_palette(frames, lint.allowed_colors(r.project))
    assert (p.check, p.severity, p.frame, p.part, p.pixel) == ("palette", "error", 2, "head", (14, 7))
    assert "#ff00ff" in p.message


# part size ----------------------------------------------------------------


@pytest.mark.parametrize("name", ["idle", "walk"])
def test_size_accepts_the_example(project_dir, name):
    _, frames = _frames(project_dir, name)
    assert lint.check_size(frames) == []


def _smaller_arm(frame):
    f = _copy(frame)
    ys, xs = np.nonzero(f.masks["arm_r"])
    f.masks["arm_r"][ys[:6], xs[:6]] = False
    return f


def test_size_points_at_the_arm_that_changes(project_dir):
    _, frames = _frames(project_dir)
    frames[1] = _smaller_arm(frames[1])
    [p] = lint.check_size(frames)
    assert (p.check, p.severity, p.frame, p.part) == ("size", "error", 1, "arm_r")
    x, y = p.pixel
    assert frames[1].masks["arm_r"][y, x]


def test_size_with_a_swapped_part_is_only_a_warning(project_dir):
    _, frames = _frames(project_dir)
    frames[1] = replace(_smaller_arm(frames[1]), swapped=frozenset({"arm_r"}))
    [p] = lint.check_size(frames)
    assert p.severity == "warning"


# silhouette ---------------------------------------------------------------


@pytest.mark.parametrize("name", ["idle", "walk"])
def test_silhouette_accepts_the_example(project_dir, name):
    _, frames = _frames(project_dir, name)
    assert lint.check_silhouette(frames, loop=True) == []


def test_silhouette_points_at_a_height_jump(project_dir):
    _, frames = _frames(project_dir)
    frames[2] = _copy(frames[2])
    top = np.nonzero(frames[2].mat.any(axis=1))[0][0]
    frames[2].mat[top : top + 3] = 0
    problems = lint.check_silhouette(frames, loop=True)
    assert {(p.check, p.severity, p.frame) for p in problems} >= {("silhouette", "warning", 2)}
    assert any("height" in p.message and p.part == "head" for p in problems)


def test_silhouette_does_not_apply_to_an_animation_without_loop(project_dir):
    _, frames = _frames(project_dir)
    frames[2] = _copy(frames[2])
    frames[2].mat[:16] = 0
    assert lint.check_silhouette(frames, loop=False) == []


# orphan pixels ------------------------------------------------------------


def _with_orphans(frame, how_many):
    f = _copy(frame)
    for k in range(how_many):
        f.mat[2 + 2 * k, 2] = 1  # loose skin, no neighbour
    return f


def test_example_has_no_orphan_pixel(project_dir):
    for name in ("idle", "walk"):
        r, frames = _frames(project_dir, name)
        ids = lint.detail_ids(r.project)
        assert [p for f in frames for p in lint.check_orphans([f], ids)] == [], name


def test_up_to_two_orphans_per_frame_are_tolerated(project_dir):
    r, frames = _frames(project_dir)
    frames[0] = _with_orphans(frames[0], 2)
    assert lint.check_orphans(frames, lint.detail_ids(r.project)) == []


def test_orphans_points_at_each_pixel_when_there_are_more_than_two(project_dir):
    r, frames = _frames(project_dir)
    frames[3] = _with_orphans(frames[3], 3)
    problems = lint.check_orphans(frames, lint.detail_ids(r.project))
    assert [(p.frame, p.pixel, p.severity) for p in problems] == [
        (3, (2, 2), "warning"), (3, (2, 4), "warning"), (3, (2, 6), "warning")
    ]


# outline ------------------------------------------------------------------


@pytest.mark.parametrize("name", ["idle", "walk"])
def test_outline_accepts_the_example(project_dir, name):
    _, frames = _frames(project_dir, name)
    assert lint.check_outline(frames) == []


def test_broken_outline_is_an_error_at_the_exposed_pixel(project_dir):
    _, frames = _frames(project_dir)
    f = frames[1] = _copy(frames[1])
    y = int(np.nonzero(f.mat.any(axis=1))[0][0])
    x = int(np.nonzero(f.mat[y])[0][0])
    f.rgba[y - 1, x] = 0  # removes the outline above
    [p] = lint.check_outline(frames)
    assert (p.severity, p.frame, p.pixel, p.part) == ("error", 1, (x, y), "head")


def test_doubled_corner_outline_is_a_warning(project_dir):
    _, frames = _frames(project_dir)
    f = frames[0] = _copy(frames[0])
    f.rgba[1:3, 1:3] = (1, 1, 1, 255)  # 2x2 block of outline only
    [p] = lint.check_outline(frames)
    assert (p.severity, p.frame, p.pixel) == ("warning", 0, (1, 1))


# loop ---------------------------------------------------------------------


@pytest.mark.parametrize("name", ["idle", "walk"])
def test_loop_accepts_the_example(project_dir, name):
    _, frames = _frames(project_dir, name)
    assert lint.check_loop(frames, loop=True) == []


def test_loop_that_jumps_is_an_error(project_dir):
    _, frames = _frames(project_dir)
    drift = [_copy(frames[0]) for _ in range(4)]
    for k, f in enumerate(drift):  # each frame changes 10 more pixels and never goes back
        f.rgba[6, 12 : 12 + 2 * k] = (1, 2, 3, 255)
    [p] = lint.check_loop(drift, loop=True)
    assert (p.check, p.severity, p.frame, p.part, p.pixel) == ("loop", "error", 3, "head", (12, 6))
    assert lint.check_loop(drift, loop=False) == []


def test_loop_with_a_repeated_frame_at_the_seam_is_a_warning(project_dir):
    _, frames = _frames(project_dir)
    frames[-1] = frames[0]
    [p] = lint.check_loop(frames, loop=True)
    assert p.severity == "warning" and "repeats" in p.message


# figure cut off ------------------------------------------------------------


def test_bounds_accepts_the_example(project_dir):
    _, frames = _frames(project_dir)
    assert lint.check_bounds(frames) == []


def test_bounds_points_at_a_pixel_on_the_border(project_dir):
    _, frames = _frames(project_dir)
    frames[2] = _copy(frames[2])
    frames[2].mat[31, 14] = 1
    [p] = lint.check_bounds(frames)
    assert (p.check, p.severity, p.frame, p.pixel) == ("bounds", "error", 2, (14, 31))


# flicker -------------------------------------------------------------------


def _a_head_pixel(frame):
    """A head pixel with the base tone, in the part's own coordinates."""
    ys, xs = np.nonzero(frame.masks["head"] & (frame.tones == 1))
    x, y = int(xs[0]), int(ys[0])
    ox, oy = frame.anchors["head"]
    return x - ox, y - oy


def _change_tone(frame, relative, tone=2):
    f = _copy(frame)
    ox, oy = f.anchors["head"]
    x, y = ox + relative[0], oy + relative[1]
    f.tones[y, x] = tone
    return f, (x, y)


def _same(project_dir, n=4):
    _, frames = _frames(project_dir)
    return [_copy(frames[0]) for _ in range(n)]


def test_flicker_points_at_the_pixel_that_changes_and_goes_back(project_dir):
    frames = _same(project_dir)
    frames[2], pixel = _change_tone(frames[2], _a_head_pixel(frames[0]))
    [p] = lint.check_flicker(frames, loop=True)
    assert (p.check, p.severity, p.frame, p.part, p.pixel) == ("flicker", "warning", 2, "head", pixel)


def test_flicker_follows_the_part_when_it_only_shifts(project_dir):
    _, originals = _frames(project_dir)  # on frame 2 the head is 1 pixel above frame 0
    base, high = originals[0], originals[2]
    assert base.anchors["head"] != high.anchors["head"]
    relative = _a_head_pixel(base)
    flickering, pixel = _change_tone(high, relative)
    problems = lint.check_flicker([base, flickering, base], loop=False)
    assert [(p.frame, p.pixel) for p in problems if p.part == "head" and p.pixel == pixel] == [(1, pixel)]


def test_flicker_counts_held_frames_as_one_drawing(project_dir):
    frames = _same(project_dir, 5)
    relative = _a_head_pixel(frames[0])
    frames[2], _ = _change_tone(frames[2], relative)
    frames[3] = _copy(frames[2])
    assert [p.frame for p in lint.check_flicker(frames, loop=True)] == [2]


def test_flicker_applies_across_the_loop_and_not_at_the_ends_without_loop(project_dir):
    frames = _same(project_dir)
    frames[0], _ = _change_tone(frames[0], _a_head_pixel(frames[1]))
    assert [p.frame for p in lint.check_flicker(frames, loop=True)] == [0]
    assert lint.check_flicker(frames, loop=False) == []


def test_flicker_ignores_a_rotated_part_and_a_change_that_does_not_go_back(project_dir):
    frames = _same(project_dir)
    relative = _a_head_pixel(frames[0])
    frames[2], _ = _change_tone(frames[2], relative)
    frames[2] = replace(frames[2], angles={**frames[2].angles, "head": 15.0})
    assert lint.check_flicker(frames, loop=True) == []
    step = _same(project_dir)
    step[2], _ = _change_tone(step[2], relative)
    step[3], _ = _change_tone(step[3], relative)
    assert lint.check_flicker(step, loop=False) == []


# runner and lint.toml ------------------------------------------------------

from PIL import Image
from typer.testing import CliRunner

from pixelrig.anim import generate_animation
from pixelrig.cli import app

runner = CliRunner()


def _without_lint_toml(folder):
    (folder / "lint.toml").unlink(missing_ok=True)


def test_checking_the_example_passes_with_the_lint_toml(project_dir):
    report = lint.check(project_dir)
    assert report.problems == [] and report.leftovers == []
    assert {p.check for p in report.accepted} == {"outline", "size"}
    assert {p.character for p in report.accepted} == {"hero_side", "hero_left"}  # none in the front view
    assert report.errors == []


def test_checking_without_lint_toml_shows_the_warnings(project_dir):
    _without_lint_toml(project_dir)
    report = lint.check(project_dir, "hero_side", "attack_side")
    assert {p.severity for p in report.problems} == {"warning"}
    assert sum(p.check == "outline" for p in report.problems) >= 3
    assert all(p.character == "hero_side" and p.animation == "attack_side" for p in report.problems)


def test_check_reports_an_entry_that_matches_nothing(project_dir):
    (project_dir / "lint.toml").write_text(
        '[[accept]]\ncheck = "loop"\npart = "torso"\nanimation = "idle"\n', encoding="utf-8"
    )
    report = lint.check(project_dir)
    assert report.leftovers == ["lint.toml:1: the 'loop' entry matched no warning"]


@pytest.mark.parametrize(
    "text, line, excerpt",
    [
        ('[[accept]]\ncheck = "shine"\n', 2, "expected one of: palette"),
        ('[[accept]]\nreason = "x"\n', 1, "check is missing"),
        ('[[accept]]\ncheck = "flicker"\ncolor = 1\n', 3, "unknown field 'color'"),
        ('[[accept]]\ncheck = "flicker"\nframe = "one"\n', 3, "expected an integer"),
        ('[[accept]]\ncheck = "flicker"\npixel = [1]\n', 3, "expected [x, y]"),
        ('[[accepted]]\ncheck = "flicker"\n', 1, "expected [[accept]]"),
    ],
)
def test_invalid_lint_toml(project_dir, text, line, excerpt):
    (project_dir / "lint.toml").write_text(text, encoding="utf-8")
    with pytest.raises(FormatError) as error:
        lint.check(project_dir)
    assert f"lint.toml:{line}:" in str(error.value) and excerpt in str(error.value)


def test_an_error_cannot_be_accepted(project_dir):
    replace_in_file(project_dir / "rigs" / "humanoid.toml", "position = [16, 22]", "position = [16, 23]")
    (project_dir / "lint.toml").write_text('[[accept]]\ncheck = "bounds"\npart = "leg_r"\n', encoding="utf-8")
    report = lint.check(project_dir, "hero", "idle")
    [p] = report.problems
    assert (p.check, p.severity, p.frame) == ("bounds", "error", 0)
    assert p.part.startswith("leg") and p.pixel[1] == 31


def test_color_outside_the_palette_on_the_sheet_is_a_single_error(project_dir):
    files = generate_animation(project_dir, "hero", "idle")
    sheet = Image.open(files.spritesheet).convert("RGBA")
    sheet.putpixel((32 * 2 + 14, 7), (255, 0, 255, 255))
    sheet.putpixel((32 * 3 + 14, 7), (255, 0, 255, 255))
    sheet.save(files.spritesheet)
    [p] = lint.check(project_dir).problems
    assert (p.check, p.severity, p.frame, p.part, p.pixel) == ("sheet", "error", 2, "head", (14, 7))
    assert "hero_idle.png" in p.message and "#ff00ff" in p.message


def test_old_sheet_after_a_color_change_is_reported_once(project_dir):
    generate_animation(project_dir, "hero", "idle")
    replace_in_file(project_dir / "project.toml", '"#3a6ea5"', '"#aa3333"')
    [p] = lint.check(project_dir, "hero", "idle").problems
    assert p.check == "sheet" and "out of date" in p.message


def test_sheet_with_another_number_of_frames_is_reported_once(project_dir):
    generate_animation(project_dir, "hero", "idle")
    replace_in_file(project_dir / "anims" / "idle.toml", "frames = 4", "frames = 8")
    problems = [p for p in lint.check(project_dir, "hero", "idle").problems if p.check == "sheet"]
    [p] = problems
    assert p.severity == "warning" and "4 frames" in p.message and "8" in p.message


def test_corrupted_sheet_becomes_a_message(project_dir):
    (project_dir / "output").mkdir(exist_ok=True)
    (project_dir / "output" / "hero_idle.png").write_bytes(b"this is not a png")
    [p] = lint.check(project_dir, "hero", "idle").problems
    assert p.check == "sheet" and "not a readable PNG" in p.message


def test_without_a_sheet_the_check_did_not_run(project_dir):
    lines = lint.summary(lint.check(project_dir, "hero", "idle"))
    assert any(l.startswith("did not run: sheet") for l in lines)
    assert "sheet" not in next(l for l in lines if l.startswith("passed:"))


def test_cli_check(project_dir):
    clean = runner.invoke(app, ["check", "-p", str(project_dir)])
    assert clean.exit_code == 0, clean.output
    assert "0 errors, 0 warnings" in clean.output
    _without_lint_toml(project_dir)
    warnings = runner.invoke(app, ["check", "hero_side", "attack_side", "-p", str(project_dir)])
    assert warnings.exit_code == 0  # a warning does not fail
    assert "warning [outline] hero_side/attack_side frame " in warnings.output
    replace_in_file(project_dir / "rigs" / "humanoid.toml", "position = [16, 22]", "position = [16, 23]")
    error = runner.invoke(app, ["check", "-p", str(project_dir)])
    assert error.exit_code == 1 and "error [bounds]" in error.output


# approve and review ---------------------------------------------------------


def test_approve_copies_the_current_frames_to_reference(project_dir):
    files = lint.approve(project_dir, "hero", "idle")
    assert [f.relative_to(project_dir).as_posix() for f in files] == [
        "reference/hero_idle.png", "reference/hero_idle.json"
    ]
    _, frames = _frames(project_dir)
    saved = np.array(Image.open(files[0]).convert("RGBA"))
    assert np.array_equal(saved, np.concatenate([f.rgba for f in frames], axis=1))


def test_review_without_a_reference_says_what_to_do(project_dir):
    with pytest.raises(FormatError, match="pixelrig approve hero idle"):
        lint.review(project_dir, "hero", "idle")


def test_review_puts_reference_and_new_side_by_side_at_8x(project_dir):
    lint.approve(project_dir, "hero", "idle")
    replace_in_file(project_dir / "project.toml", '"#3a6ea5"', '"#aa3333"')  # changes only the new result
    result = lint.review(project_dir, "hero", "idle")
    image = np.array(Image.open(result.image).convert("RGB"))
    assert image.shape == (30 + 4 * (32 * 8 + 8) + 8, 2 * 32 * 8 + 3 * 8, 3)
    left, right = image[:, 8 : 8 + 256], image[:, 8 + 256 + 8 : -8]
    assert (left == (0x3A, 0x6E, 0xA5)).all(axis=2).any()
    assert not (left == (0xAA, 0x33, 0x33)).all(axis=2).any()
    assert (right == (0xAA, 0x33, 0x33)).all(axis=2).any()


def test_review_brings_the_ascii_and_the_problems(project_dir):
    lint.approve(project_dir, "hero_side", "attack_side")
    _without_lint_toml(project_dir)
    result = lint.review(project_dir, "hero_side", "attack_side")
    assert result.text == result.text_file.read_text(encoding="utf-8")
    assert result.text.count("legend:") == 8 and "frame 7" in result.text
    assert "warning [outline] hero_side/attack_side frame " in result.text


def test_review_accepts_a_reference_with_another_number_of_frames(project_dir):
    lint.approve(project_dir, "hero", "idle")
    replace_in_file(project_dir / "anims" / "idle.toml", "frames = 4", "frames = 5")
    result = lint.review(project_dir, "hero", "idle")
    assert Image.open(result.image).height == 30 + 5 * (32 * 8 + 8) + 8


def test_cli_approve_and_review(project_dir):
    assert runner.invoke(app, ["approve", "hero", "idle", "-p", str(project_dir)]).exit_code == 0
    result = runner.invoke(app, ["review", "hero", "idle", "-p", str(project_dir)])
    assert result.exit_code == 0, result.output
    assert "hero_idle_review.png" in result.output and "legend:" in result.output
    error = runner.invoke(app, ["review", "hero", "walk", "-p", str(project_dir)])
    assert error.exit_code == 1 and "pixelrig approve hero walk" in error.output


def test_review_sheet_titles_only_use_letters_the_font_has():
    """Pillow's default font has no accented letters: they would come out as a square."""
    from pixelrig.export import REVIEW_TITLES

    assert REVIEW_TITLES == ("approved", "new")
    assert all(title.isascii() for title in REVIEW_TITLES)


# review findings -------------------------------------------------------------


def _wide_arm(folder):
    text = (folder / "parts" / "arm.toml").read_text(encoding="utf-8")
    text = text.replace('"arm"', '"arm_wide"').replace("[3, 6]", "[4, 6]")
    text = text.replace('".C."', '".C.."').replace('"CCC"', '"CCCC"')
    (folder / "parts" / "arm_wide.toml").write_text(text, encoding="utf-8")


def _anim(folder, name, keys, frames=4, loop="false"):
    (folder / "anims" / f"{name}.toml").write_text(
        f'[animation]\nname = "{name}"\nframes = {frames}\nfps = 8\nloop = {loop}\ninterpolation = "step"\n\n{keys}',
        encoding="utf-8",
    )


def test_size_judges_each_frame_against_the_part_in_the_toml(project_dir):
    _wide_arm(project_dir)
    _anim(project_dir, "t", '[[key]]\nframe = 1\nswap = { arm_r = "arm_wide" }\nhold = 2\n')
    _, frames = _frames(project_dir, "t")
    problems = lint.check_size(frames)
    assert [(p.frame, p.part, p.severity) for p in problems] == [(f, "arm_r", "warning") for f in (1, 2, 3)]


def test_size_tolerates_rotation(project_dir):
    for degrees in (20, 45, 70, -135):
        _anim(project_dir, "g", f"[[key]]\nframe = 0\nbones = {{ arm_r = {degrees}, forearm_r = {degrees} }}\n")
        _, frames = _frames(project_dir, "g")
        assert lint.check_size(frames) == [], degrees


def test_bone_that_only_gets_a_part_through_swap(project_dir):
    with (project_dir / "rigs" / "humanoid.toml").open("a", encoding="utf-8") as rig:
        rig.write('\n[[bone]]\nname = "weapon"\nparent = "torso"\nposition = [6, -4]\nz = 7\n')
    _anim(project_dir, "a", '[[key]]\nframe = 1\nswap = { weapon = "forearm" }\n[[key]]\nframe = 2\n')
    report = lint.check(project_dir, "hero", "a")
    assert report.errors == []
    assert not any(p.check == "size" for p in report.problems)


def test_flicker_catches_a_material_change(project_dir):
    frames = _same(project_dir)
    relative = _a_head_pixel(frames[0])
    f, pixel = _change_tone(frames[2], relative, tone=1)
    f.mat[pixel[1], pixel[0]] = 3
    frames[2] = f
    [p] = lint.check_flicker(frames, loop=True)
    assert (p.frame, p.part, p.pixel) == (2, "head", pixel) and "material" in p.message


def test_flicker_applies_with_a_small_turn_and_another_part_moving(project_dir):
    frames = _same(project_dir, 6)
    relative = _a_head_pixel(frames[0])
    frames[2], _ = _change_tone(frames[2], relative)
    frames[3], _ = _change_tone(frames[3], relative)
    frames[3].masks["arm_r"][:, :] = False  # another part changes in the middle of the flicker
    frames[1] = replace(frames[1], angles={**frames[1].angles, "head": 2.0})
    assert [(p.frame, p.part) for p in lint.check_flicker(frames, loop=True)] == [(2, "head")]


def test_loop_reports_the_jumping_part_even_with_another_moving_more(project_dir):
    frames = _same(project_dir)
    for k, f in enumerate(frames):
        x, y = f.anchors["leg_r"]
        frames[k] = replace(f, anchors={**f.anchors, "leg_r": (x, y - 9 * (k % 2))})
        frames[k].rgba[0, : 20 * (k % 2)] = (1, 2, 3, 255)  # inner steps with a lot of change
    frames[3] = replace(frames[3], anchors={**frames[3].anchors, "leg_r": frames[2].anchors["leg_r"]})
    for k, f in enumerate(frames):  # the arm rises 2 px per frame and drops 6 at once at the seam
        x, y = f.anchors["arm_r"]
        frames[k] = replace(f, anchors={**f.anchors, "arm_r": (x, y - 2 * k)})
    problems = lint.check_loop(frames, loop=True)
    assert [(p.severity, p.frame, p.part) for p in problems] == [("error", 3, "arm_r")]


def test_a_check_that_did_not_run_never_passed(project_dir):
    replace_in_file(project_dir / "rigs" / "humanoid.toml", "position = [16, 22]", "position = [16, 23]")
    report = lint.check(project_dir, "hero", "idle")
    lines = lint.summary(report)
    passed = next(l for l in lines if l.startswith("passed:"))
    assert passed == "passed: none" and report.leftovers == []
    assert any(l.startswith("did not run: ") and "flicker" in l and "does not fit" in l for l in lines)


def test_project_without_outline_does_not_say_the_outline_passed(project_dir):
    replace_in_file(project_dir / "project.toml", 'outline = "selective"', 'outline = "none"')
    lines = lint.summary(lint.check(project_dir, "hero", "idle"))
    assert "outline" not in next(l for l in lines if l.startswith("passed:"))
    assert any(l.startswith("did not run: outline") for l in lines)


@pytest.mark.parametrize("size", ["[48, 48]", "[40, 32]"])
def test_review_refuses_a_reference_of_another_size(project_dir, size):
    lint.approve(project_dir, "hero", "idle")
    replace_in_file(project_dir / "project.toml", "base_size = [32, 32]", f"base_size = {size}")
    with pytest.raises(FormatError, match="hero_idle.json.*32x32"):
        lint.review(project_dir, "hero", "idle")


@pytest.mark.parametrize("file, content", [("png", b"junk"), ("json", b"{junk")])
def test_review_with_a_corrupted_reference(project_dir, file, content):
    lint.approve(project_dir, "hero", "idle")
    (project_dir / "reference" / f"hero_idle.{file}").write_bytes(content)
    with pytest.raises(FormatError, match=f"hero_idle.{file}"):
        lint.review(project_dir, "hero", "idle")


@pytest.mark.parametrize(
    "text, excerpt",
    [
        ('[accept]\ncheck = "flicker"\npart = "torso"\n', "expected [[accept]]"),
        ("accept = 1\n", "expected [[accept]]"),
        ('accept = ["flicker"]\n', "expected [[accept]]"),
        ('[[accept]]\ncheck = "flicker"\n', "part is missing"),
    ],
)
def test_badly_written_lint_toml_never_crashes(project_dir, text, excerpt):
    (project_dir / "lint.toml").write_text(text, encoding="utf-8")
    with pytest.raises(FormatError) as error:
        lint.check(project_dir)
    assert "lint.toml:1:" in str(error.value) and excerpt in str(error.value)


def test_leftover_is_not_reported_in_a_filtered_check(project_dir):
    assert lint.check(project_dir, "hero", "idle").leftovers == []
    (project_dir / "lint.toml").write_text(
        '[[accept]]\ncheck = "flicker"\npart = "torso"\n', encoding="utf-8"
    )  # only matches in walk
    assert lint.check(project_dir, "hero", "idle").leftovers == []


def _post(folder):
    (folder / "rigs" / "post.toml").write_text(
        '[[bone]]\nname = "base"\nparent = ""\nposition = [16, 20]\nz = 0\n', encoding="utf-8"
    )
    (folder / "characters" / "post.toml").write_text(
        '[character]\nname = "post"\nrig = "post"\n\n[parts]\nbase = "head"\n', encoding="utf-8"
    )


def test_characters_of_different_rigs_do_not_abort_the_check(project_dir):
    _post(project_dir)
    report = lint.check(project_dir)
    assert report.errors == []
    assert ("hero", "walk") in report.animations
    assert any("post/walk" in line and "another rig" in line for line in lint.summary(report))


def test_requested_combination_that_does_not_exist_becomes_an_error_with_the_file(project_dir):
    _post(project_dir)
    report = lint.check(project_dir, "post", "walk")
    assert report.errors and "walk.toml:" in report.errors[0]
    assert "passed: none" in lint.summary(report)
    result = runner.invoke(app, ["check", "post", "walk", "-p", str(project_dir)])
    assert result.exit_code == 1 and "Traceback" not in result.output and "walk.toml:" in result.output


def test_a_broken_animation_does_not_hide_the_others(project_dir):
    _anim(project_dir, "crooked", "[[key]]\nframe = 0\nbones = { wing = 3 }\n")
    report = lint.check(project_dir)
    assert ("hero", "idle") in report.animations and any("crooked.toml:" in e for e in report.errors)


def test_file_that_is_not_utf8_and_key_that_is_not_a_table(project_dir):
    (project_dir / "anims" / "idle.toml").write_bytes(b'[animation]\nname = "p\xe9"\n')
    with pytest.raises(FormatError, match="idle.toml.*UTF-8"):
        render_animation(project_dir, "hero", "idle")
    (project_dir / "anims" / "walk.toml").write_text("key = [1]\n[animation]\nframes = 2\nfps = 1\n", encoding="utf-8")
    with pytest.raises(FormatError, match="walk.toml.*\\[\\[key\\]\\]"):
        render_animation(project_dir, "hero", "walk")


@pytest.mark.parametrize(
    "failure, code, excerpt",
    [
        (PermissionError(13, "Permission denied", "output/x.png"), 1, "output/x.png: Permission denied"),
        (RuntimeError("broke"), 2, "internal pixelrig error"),
    ],
)
def test_cli_never_shows_a_traceback(project_dir, monkeypatch, failure, code, excerpt):
    def explode(*a, **k):
        raise failure

    monkeypatch.setattr("pixelrig.cli.check", explode)
    result = runner.invoke(app, ["check", "-p", str(project_dir)])
    assert result.exit_code == code and excerpt in result.output
    assert "Traceback" not in result.output


def _passed(folder, *combination):
    lines = lint.summary(lint.check(folder, *combination))
    return next(l for l in lines if l.startswith("passed:")), lines


def test_without_outline_bounds_does_not_show_up_as_passed(project_dir):
    replace_in_file(project_dir / "project.toml", 'outline = "selective"', 'outline = "none"')
    passed, lines = _passed(project_dir, "hero", "idle")
    assert "bounds" not in passed
    assert any(l.startswith("did not run:") and "bounds" in l for l in lines)


@pytest.mark.parametrize("frames, loop", [(1, "true"), (1, "false"), (2, "false")])
def test_too_few_frames_to_compare_is_did_not_run(project_dir, frames, loop):
    _anim(project_dir, "short", "[[key]]\nframe = 0\n", frames=frames, loop=loop)
    passed, lines = _passed(project_dir, "hero", "short")
    assert "flicker" not in passed and "silhouette" not in passed
    assert any(l.startswith("did not run:") and "flicker" in l for l in lines)


@pytest.mark.parametrize(
    "file, old, new, where",
    [
        ("project.toml", 'light = "top-left"', "light = [1]", r"project\.toml:\d+: .*light"),
        ("project.toml", 'light = "top-left"', "light = {}", r"project\.toml:\d+: .*light"),
        ("rigs/humanoid.toml", None, "bone = [1]\n", r"humanoid\.toml:\d+: .*\[\[bone\]\]"),
        ("rigs/humanoid.toml", None, "bone = [[1, 2]]\n", r"humanoid\.toml:\d+: .*\[\[bone\]\]"),
    ],
)
def test_wrong_type_in_the_toml_names_the_file(project_dir, file, old, new, where):
    path = project_dir / file
    if old:
        replace_in_file(path, old, new)
    else:
        path.write_text(new, encoding="utf-8")
    result = runner.invoke(app, ["check", "-p", str(project_dir)])
    assert result.exit_code == 1, result.output
    assert re.search(where, result.output), result.output
    assert "internal pixelrig error" not in result.output


def test_loop_reports_only_the_highest_bone_that_jumps(project_dir):
    _anim(project_dir, "d", "[[key]]\nframe = 0\n[[key]]\nframe = 1\npos = { torso = [0, -1] }\n"
          "[[key]]\nframe = 2\npos = { torso = [0, -2] }\n[[key]]\nframe = 3\npos = { torso = [0, -3] }\n", loop="true")
    _, frames = _frames(project_dir, "d")
    assert [p.part for p in lint.check_loop(frames, loop=True)] == ["torso"]


def test_loop_reports_the_child_that_also_jumps_on_its_own(project_dir):
    keys = "".join(
        f"[[key]]\nframe = {k}\npos = {{ torso = [0, -{k}], arm_r = [{k}, 0] }}\n" for k in range(4)
    )
    _anim(project_dir, "e", keys, loop="true")
    _, frames = _frames(project_dir, "e")
    assert sorted(p.part for p in lint.check_loop(frames, loop=True)) == ["arm_r", "torso"]
