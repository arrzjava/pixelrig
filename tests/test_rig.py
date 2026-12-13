from collections import deque

import numpy as np
import pytest

from pixelrig.loader import load_character, load_project
from pixelrig.render import _darken, finalize, material_ids, part_materials
from pixelrig.rig import (
    assemble_character,
    draw_order,
    forward_kinematics,
    rotate_materials,
    rotate_vector,
    round_half_up,
    small_offset,
)

from conftest import replace_in_file


def _load(project_dir):
    project = load_project(project_dir / "project.toml")
    return project, load_character(project_dir, "hero", project)


def _assemble(project_dir, pose=None):
    project, character = _load(project_dir)
    return project, character, assemble_character(character, project, pose)


def _center(mask):
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.mean()


# --------------------------------------------------------------------------
# matrix rotation
# --------------------------------------------------------------------------


def test_rotation_of_zero_degrees_changes_nothing():
    mat = np.array([[1, 2], [0, 3]], dtype=np.int16)
    rotated, pivot = rotate_materials(mat, (1, 0), 0)
    assert np.array_equal(rotated, mat) and pivot == (1, 0)


def test_rotation_of_90_degrees_turns_the_horizontal_bar_downwards():
    # A positive angle is clockwise on screen: what pointed right now points down.
    bar = np.ones((1, 5), dtype=np.int16)
    rotated, (px, py) = rotate_materials(bar, (0, 0), 90)
    ys, xs = np.nonzero(rotated)
    assert sorted(zip(xs.tolist(), ys.tolist())) == [(px, py + i) for i in range(5)]


def test_rotation_of_minus_90_degrees_turns_the_bar_upwards():
    bar = np.ones((1, 5), dtype=np.int16)
    rotated, (px, py) = rotate_materials(bar, (0, 0), -90)
    ys, xs = np.nonzero(rotated)
    assert sorted(zip(xs.tolist(), ys.tolist())) == sorted((px, py - i) for i in range(5))


def test_rotation_invents_no_material():
    rng = np.random.default_rng(7)
    mat = rng.integers(0, 4, size=(9, 7)).astype(np.int16)
    for degrees in (13, 20, -20, 33, 45, 90, 137, -170):
        rotated, _ = rotate_materials(mat, (3, 4), degrees)
        assert set(np.unique(rotated)) <= set(np.unique(mat)), f"{degrees} degrees"


def test_rotation_roughly_preserves_the_area():
    # The majority downscale eats the corners a little (a 49 pixel square at 45 degrees keeps 41),
    # but the figure does not shrink or swell grossly.
    square = np.ones((7, 7), dtype=np.int16)
    for degrees in (20, 30, 45, -20):
        rotated, _ = rotate_materials(square, (3, 3), degrees)
        assert 39 <= int((rotated > 0).sum()) <= 59, f"{degrees} degrees: {(rotated > 0).sum()}"


def test_small_offset_is_at_most_1_pixel():
    bar = np.ones((12, 3), dtype=np.int16)  # long, pivot at the top
    assert small_offset(bar, (1, 0), 0) == (0, 0)
    for degrees in (-9.9, -5, 5, 9.9):
        dx, dy = small_offset(bar, (1, 0), degrees)
        assert abs(dx) <= 1 and abs(dy) <= 1
    # clockwise (positive) with the body hanging down moves the center to the left
    assert small_offset(bar, (1, 0), 9)[0] == -1
    assert small_offset(bar, (1, 0), -9)[0] == 1


def test_below_10_degrees_the_part_only_shifts(project_dir):
    _, _, at_zero = _assemble(project_dir)
    _, _, at_five = _assemble(project_dir, {"leg_r": 5})
    before, after = at_zero.masks["leg_r"], at_five.masks["leg_r"]
    assert before.sum() == after.sum()  # same drawing, it was not rotated
    _, character = _load(project_dir)
    leg = character.parts["leg_r"]
    raw = part_materials(leg, load_project(project_dir / "project.toml")).mat
    dx, dy = small_offset(raw, leg.pivot, 5)
    assert np.array_equal(np.roll(before, (dy, dx), axis=(0, 1)), after)


# --------------------------------------------------------------------------
# forward kinematics
# --------------------------------------------------------------------------


def test_round_to_the_nearest_pixel():
    assert [round_half_up(v) for v in (0.2, 0.5, 1.49, -0.4, -0.6, -1.5)] == [0, 1, 1, 0, -1, -1]


def test_kinematics_at_rest_adds_the_parent_positions(project_dir):
    _, character = _load(project_dir)
    t = forward_kinematics(character.rig)
    assert t["hips"].origin == (16, 22)
    assert t["torso"].origin == (16, 21)
    assert t["head"].origin == (16, 13)
    assert t["arm_r"].origin == (19, 14)
    assert t["forearm_r"].origin == (19, 18)
    assert t["arm_l"].origin == (12, 14)
    assert t["leg_l"].origin == (14, 23)
    assert all(x.angle == 0 for x in t.values())


def test_kinematics_with_the_torso_at_90_degrees(project_dir):
    _, character = _load(project_dir)
    t = forward_kinematics(character.rig, {"torso": 90})
    assert t["torso"].origin == (16, 21)  # the torso pivot does not move
    assert t["head"].origin == (24, 21)  # (0, -8) rotated 90 degrees clockwise becomes (8, 0)
    assert t["arm_r"].origin == (23, 24)  # (3, -7) becomes (7, 3)
    assert t["forearm_r"].origin == (19, 24)  # (0, 4) becomes (-4, 0), added to the arm
    assert t["hips"].origin == (16, 22) and t["leg_r"].origin == (18, 23)  # outside the torso


def test_kinematics_adds_the_parent_angles(project_dir):
    _, character = _load(project_dir)
    t = forward_kinematics(character.rig, {"torso": 20, "arm_r": 30})
    assert t["torso"].angle == 20
    assert t["head"].angle == 0  # inherits_rotation = false: does not turn with the torso
    assert t["arm_r"].angle == 50
    assert t["forearm_r"].angle == 50
    assert t["leg_r"].angle == 0 and t["arm_l"].angle == 20


def test_kinematics_rejects_an_unknown_bone(project_dir):
    from pixelrig.loader import FormatError

    _, character = _load(project_dir)
    with pytest.raises(FormatError, match="bone 'elbow' is not in the rig 'humanoid'"):
        forward_kinematics(character.rig, {"elbow": 10})


def test_left_arm_is_behind_the_body(project_dir):
    _, character = _load(project_dir)
    rig = character.rig
    order = draw_order(rig)
    assert rig.bones["arm_l"].z < 0 and rig.bones["forearm_l"].z < 0
    assert order.index("forearm_l") < order.index("arm_l") < order.index("hips")
    assert order.index("hips") < order.index("torso") < order.index("head")
    assert order.index("head") < order.index("arm_r")


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------


def test_rotating_the_torso_moves_head_and_arms_with_it(project_dir):  # the head only changes position
    _, _, rest = _assemble(project_dir)
    _, _, turned = _assemble(project_dir, {"torso": 20})
    pivot = (16.5, 21.5)  # center of the torso pivot pixel
    for bone in ("arm_r", "forearm_r", "arm_l", "forearm_l"):
        x0, y0 = (c + 0.5 for c in _center(rest.masks[bone]))
        x1, y1 = (c + 0.5 for c in _center(turned.masks[bone]))
        # the bone is a rigid body attached to the torso: its center turns 20 degrees around the torso pivot
        ex, ey = rotate_vector(x0 - pivot[0], y0 - pivot[1], 20)
        assert abs(x1 - (pivot[0] + ex)) <= 1.0, f"{bone}: x {x1:.2f}, expected {pivot[0] + ex:.2f}"
        assert abs(y1 - (pivot[1] + ey)) <= 1.0, f"{bone}: y {y1:.2f}, expected {pivot[1] + ey:.2f}"
        assert x1 > x0, f"{bone} did not move to the right"
    # the head follows the neck (8 pixels from the pivot: moves about 8 * sin(20) = 2.7 to the right)
    assert 2.0 <= _center(turned.masks["head"])[0] - _center(rest.masks["head"])[0] <= 3.6
    # what is not attached to the torso does not move
    for bone in ("hips", "leg_r", "leg_l"):
        assert np.array_equal(rest.masks[bone], turned.masks[bone]), bone


def test_torso_the_other_way_moves_everything_to_the_left(project_dir):
    _, _, rest = _assemble(project_dir)
    _, _, turned = _assemble(project_dir, {"torso": -20})
    for bone in ("head", "arm_r", "forearm_r"):
        assert _center(turned.masks[bone])[0] < _center(rest.masks[bone])[0] - 1.0, bone


@pytest.mark.parametrize("pose", [{}, {"torso": 20}, {"torso": -20}, {"torso": 37, "head": -15}])
def test_no_color_outside_the_palette_after_rotating(project_dir, pose):
    project, _, assembly = _assemble(project_dir, pose)
    ids = set(material_ids(project).values())
    assert set(np.unique(assembly.materials.mat)) <= ids | {0}

    allowed = {color for ramp in project.palette.values() for color in ramp}
    allowed |= {_darken(ramp[0]) for ramp in project.palette.values()}  # selective outline
    rgba = finalize(assembly.materials, project).rgba
    opaque = rgba[rgba[:, :, 3] > 0]
    assert (opaque[:, 3] == 255).all(), "only fully opaque pixels"
    used = {tuple(int(c) for c in px[:3]) for px in opaque}
    assert used <= allowed, f"outside the palette: {sorted(used - allowed)}"


def test_rest_pose_fits_in_the_frame_without_cutting_anything(project_dir):
    project, character, assembly = _assemble(project_dir)
    for bone, part in character.parts.items():
        raw = part_materials(part, project, character.colors).mat
        assert assembly.masks[bone].sum() == (raw > 0).sum(), f"{bone} was cut"
    ys, xs = np.nonzero(assembly.materials.mat)
    assert xs.min() >= 1 and ys.min() >= 1
    width, height = project.base_size
    assert xs.max() <= width - 2 and ys.max() <= height - 2


def _open_joints(masks, character):
    """(child, parent) pairs with a part drawn on both and no pixel in common."""
    open_ones = []
    for bone, data in character.rig.bones.items():
        if data.parent and bone in masks and data.parent in masks:
            if not (masks[bone] & masks[data.parent]).any():
                open_ones.append(f"{bone}/{data.parent}")
    return open_ones


@pytest.mark.parametrize("degrees", [0, 20, -20])
def test_joints_closed_with_the_torso_at(project_dir, degrees):
    _, character, assembly = _assemble(project_dir, {"torso": degrees})
    assert _open_joints(assembly.masks, character) == []


@pytest.mark.parametrize(
    "pose",
    [
        {"arm_r": 45, "forearm_r": 60},
        {"arm_r": -45, "forearm_r": -60},
        {"arm_l": 40, "forearm_l": -50},
        {"leg_r": 25, "leg_l": -25},
        {"head": 20},
        {"head": -20},
        {"torso": 20, "head": 15, "arm_r": -30},
    ],
)
def test_limb_and_head_joints_stay_closed_too(project_dir, pose):
    _, character, assembly = _assemble(project_dir, pose)
    assert _open_joints(assembly.masks, character) == []


def _components(cells):
    """Labels of the 4-connected components of a bool array."""
    height, width = cells.shape
    labels = np.zeros((height, width), dtype=int)
    current = 0
    for y in range(height):
        for x in range(width):
            if cells[y, x] and not labels[y, x]:
                current += 1
                queue = deque([(x, y)])
                labels[y, x] = current
                while queue:
                    cx, cy = queue.popleft()
                    for nx, ny in ((cx + 1, cy), (cx - 1, cy), (cx, cy + 1), (cx, cy - 1)):
                        if 0 <= nx < width and 0 <= ny < height and cells[ny, nx] and not labels[ny, nx]:
                            labels[ny, nx] = current
                            queue.append((nx, ny))
    return labels, current


@pytest.mark.parametrize("degrees", [0, 20, -20])
def test_whole_silhouette_without_holes_at_the_joints(project_dir, degrees):
    _, _, assembly = _assemble(project_dir, {"torso": degrees})
    filled = assembly.materials.mat > 0
    _, pieces = _components(filled)
    assert pieces == 1, f"the figure broke into {pieces} pieces"
    # emptiness surrounded by the figure (does not reach the frame border) is a hole
    padded = np.pad(~filled, 1, constant_values=True)
    labels, _ = _components(padded)
    holes = (labels != labels[0, 0]) & padded
    assert not holes.any(), f"holes at {np.argwhere(holes[1:-1, 1:-1])[:, ::-1].tolist()}"


def test_character_with_colors_swaps_the_material(project_dir):
    project, _, normal = _assemble(project_dir)
    ids = material_ids(project)
    assert (normal.materials.mat == ids["cloth"]).any()
    replace_in_file(project_dir / "characters" / "hero.toml", "[colors] ", '[colors]\ncloth = "metal"\n#')
    _, character, swapped = _assemble(project_dir)
    assert character.colors == {"cloth": "metal"}
    assert not (swapped.materials.mat == ids["cloth"]).any()
    assert (swapped.materials.mat == ids["metal"]).sum() > (normal.materials.mat == ids["metal"]).sum()


def test_ascii_letters_are_the_same_for_the_whole_character(project_dir):
    _, _, assembly = _assemble(project_dir)
    assert assembly.materials.legend == {
        "S": "skin",
        "H": "hair",
        "C": "cloth",
        "M": "metal",
        "E": "eye",
        "P": "pants",
        "L": "leather",
    }


# --------------------------------------------------------------------------
# the hero's parts
# --------------------------------------------------------------------------


def test_hero_parts_fit_in_16x16_and_overlap_at_the_pivot(project_dir):
    _, character = _load(project_dir)
    for bone, part in character.parts.items():
        assert part.size[0] <= 16 and part.size[1] <= 16, bone

    def rows_with_material(part, rows):
        return sum(any(c != "." for c in part.grid[y]) for y in rows)

    def above(part):
        return rows_with_material(part, range(0, part.pivot[1]))

    def below(part):
        return rows_with_material(part, range(part.pivot[1] + 1, part.size[1]))

    p = character.parts
    # 1 to 2 pixels past the pivot, on the parent's side, so the joint does not open when rotating
    assert 1 <= above(p["arm_r"]) <= 2
    assert 1 <= above(p["forearm_r"]) <= 2
    assert 1 <= above(p["leg_r"]) <= 2
    assert 1 <= above(p["hips"]) <= 2
    assert 1 <= below(p["torso"]) <= 2


# --------------------------------------------------------------------------
# inherits_rotation: the head follows the neck but does not turn
# --------------------------------------------------------------------------


def test_head_follows_the_neck_position_but_does_not_turn(project_dir):
    _, character, rest = _assemble(project_dir)
    assert character.rig.bones["head"].inherits_rotation is False
    assert character.rig.bones["arm_r"].inherits_rotation is True  # the default
    for degrees in (20, -20, 45):
        _, _, turned = _assemble(project_dir, {"torso": degrees})
        before, after = rest.transforms["head"], turned.transforms["head"]
        assert after.angle == 0 and after.origin != before.origin
        dx, dy = after.origin[0] - before.origin[0], after.origin[1] - before.origin[1]
        # the drawing is the same as before, only translated: no rotation at all
        assert np.array_equal(
            np.roll(rest.masks["head"], (dy, dx), axis=(0, 1)), turned.masks["head"]
        ), f"torso {degrees}"


def test_head_still_turns_by_its_own_pose_angle(project_dir):
    _, _, assembly = _assemble(project_dir, {"torso": 20, "head": 15})
    assert assembly.transforms["head"].angle == 15


def test_child_of_the_head_inherits_the_head_angle_and_not_the_torso_one(project_dir):
    # synthetic rig: root -> torso -> head (does not inherit) -> hat (inherits)
    from pixelrig.loader import Bone, Rig

    bones = {
        "torso": Bone("torso", "", (10, 10), 0),
        "head": Bone("head", "torso", (0, -5), 1, inherits_rotation=False),
        "hat": Bone("hat", "head", (0, -3), 2),
    }
    rig = Rig("test", bones, "torso", ("torso", "head", "hat"), project_dir / "x.toml")
    t = forward_kinematics(rig, {"torso": 30, "head": 10})
    assert t["head"].angle == 10
    assert t["hat"].angle == 10


# --------------------------------------------------------------------------
# detail = true: rotates as a point, stays out of the majority
# --------------------------------------------------------------------------


def test_detail_is_rotated_as_a_point_and_stamped(project_dir):
    # 5x5 of material 1 with a detail (id 2) in the center; pivot at the corner (0, 0)
    mat = np.ones((5, 5), dtype=np.int16)
    mat[2, 2] = 2
    rotated, (px, py) = rotate_materials(mat, (0, 0), 33, details={2})
    ys, xs = np.nonzero(rotated == 2)
    assert len(xs) == 1
    # detail center at (2, 2) from the pivot; rotated 33 degrees clockwise it becomes (0.588, 2.766)
    # at the destination: pivot at (px + 0.5, py + 0.5), hence the pixel containing the point
    assert (int(xs[0]), int(ys[0])) == (px + 1, py + 3)


def test_without_details_the_same_pixel_is_lost_in_the_majority():
    mat = np.ones((5, 5), dtype=np.int16)
    mat[2, 2] = 2
    rotated, _ = rotate_materials(mat, (0, 0), 33)  # without marking 2 as a detail
    assert (rotated == 2).sum() <= 1  # without the stamp, the 1 point pixel vanishes or becomes a blot


def test_adjacent_details_neither_merge_nor_vanish():
    mat = np.array([[1, 2, 2, 1, 1]], dtype=np.int16)
    for degrees in range(-180, 181, 7):
        rotated, _ = rotate_materials(mat, (0, 0), degrees, details={2})
        assert int((rotated == 2).sum()) == 2, f"{degrees} degrees"


def test_detail_leaves_no_hole_in_the_part_body():
    mat = np.ones((5, 5), dtype=np.int16)
    mat[2, 2] = 2
    rotated, _ = rotate_materials(mat, (2, 2), 40, details={2})
    # the detail position is stamped; elsewhere the body rotates entirely as material 1
    assert set(np.unique(rotated)) == {0, 1, 2}
    assert (rotated == 1).sum() >= 20


@pytest.mark.parametrize("bone", ["torso", "head"])
def test_same_number_of_eye_pixels_at_every_angle(project_dir, bone):
    project, character = _load(project_dir)
    eye = material_ids(project)["eye"]
    counts = {}
    for degrees in range(-45, 46):
        assembly = assemble_character(character, project, {bone: degrees})
        counts[degrees] = int((assembly.materials.mat == eye).sum())
    assert set(counts.values()) == {2}, {g: n for g, n in counts.items() if n != 2}


def test_same_eyes_with_torso_and_head_turning_together(project_dir):
    # Torso up to 20 degrees: the front arm (higher z than the head) does not get to cover an eye.
    # With steeper leans it may pass in front of the head, and then the eye disappears by real
    # occlusion, not because the rotation lost a detail.
    project, character = _load(project_dir)
    eye = material_ids(project)["eye"]
    for torso in range(-20, 21, 5):
        for head in range(-45, 46, 15):
            assembly = assemble_character(character, project, {"torso": torso, "head": head})
            assert int((assembly.materials.mat == eye).sum()) == 2, f"torso {torso}, head {head}"


def test_metal_buckle_is_a_detail_too(project_dir):
    project, character = _load(project_dir)
    assert project.details == frozenset({"eye", "metal"})
    metal = material_ids(project)["metal"]
    for degrees in range(-45, 46, 5):
        assembly = assemble_character(character, project, {"torso": degrees})
        assert int((assembly.materials.mat == metal).sum()) == 2, f"{degrees} degrees"


# --------------------------------------------------------------------------
# 1 pixel holes
# --------------------------------------------------------------------------


def _holes(filled):
    """Empty pixels that do not reach the border (closed holes of any size)."""
    padded = np.pad(~filled, 1, constant_values=True)
    labels, _ = _components(padded)
    return (labels != labels[0, 0]) & padded


def test_sweep_from_minus_45_to_45_leaves_no_closed_1_pixel_hole(project_dir):
    project, character = _load(project_dir)
    bad = {}
    for degrees in range(-45, 46):
        render = finalize(assemble_character(character, project, {"torso": degrees}).materials, project)
        holes = _holes(render.mat > 0)[1:-1, 1:-1]
        if holes.any():
            bad[degrees] = np.argwhere(holes)[:, ::-1].tolist()
    assert bad == {}, f"holes: {bad}"


def test_sweep_with_other_bones_leaves_no_hole_either(project_dir):
    # Including legs inwards: from 10 degrees on either side the feet touch and the crotch becomes
    # a 2 pixel pocket, which the filling (pockets of up to 3 pixels) closes.
    project, character = _load(project_dir)
    bad = {}
    for bone in ("head", "arm_r", "arm_l", "leg_r", "leg_l"):
        for degrees in range(-45, 46, 5):
            render = finalize(assemble_character(character, project, {bone: degrees}).materials, project)
            holes = _holes(render.mat > 0)
            if holes.any():
                bad[(bone, degrees)] = np.argwhere(holes[1:-1, 1:-1])[:, ::-1].tolist()
    assert bad == {}, f"holes: {bad}"


def test_the_gap_between_the_legs_stays_empty(project_dir):
    project, character = _load(project_dir)
    assembly = assemble_character(character, project)
    render = finalize(assembly.materials, project)
    margin = render.margin
    ids = material_ids(project)
    # x = 16, from the crotch (y = 24) to the ground (y = 30): no material, before or after
    for y in range(24, 31):
        assert assembly.materials.mat[y, 16] == 0, f"raw matrix at (16, {y})"
        assert render.mat[y + margin, 16 + margin] == 0, f"render at (16, {y})"
        assert render.letters[y + margin, 16 + margin] == "#"  # only the outline between the legs
    assert not (render.mat[24 + margin : 31 + margin, 16 + margin] > 0).any()
    assert ids  # the legend exists
