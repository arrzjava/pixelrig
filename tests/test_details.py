"""Detail inside the silhouette, and flicker that ignores what overlapping explains."""

import numpy as np
import pytest

from pixelrig.lint import Frame, check_flicker, check_pose
from pixelrig.loader import load_part, load_project
from pixelrig.project import init_project
from pixelrig.render import material_ids, part_materials
from pixelrig.rig import rotate_materials

BODY = [
    "....FFFFFF....",
    "..FFFFFFFFFF..",
    ".FFFFFFFFFFFF.",
    ".FFFFFFFFFFFF.",
    None,
    None,
    None,
    None,
    ".FFFFFFFFFFFF.",
    ".FFFFFFFFFFFF.",
    "..FFFFFFFFFF..",
    "....FFFFFF....",
]
# the eyes of lumi_spin_45 and lumi_spin_315, frames 1 and 7 of the spin animation
SPIN_45 = ["FFFFFFFFFBFFFB", "FFFFFFFFFOFFFO", "FFFFFFFFFOFFFO", "FFFFFFFFFFFOFF"]
SPIN_315 = ["BFFFBFFFFFFFFF", "OFFFOFFFFFFFFF", "OFFFOFFFFFFFFF", "FFOFFFFFFFFFFF"]


@pytest.fixture
def game(tmp_path):
    folder = tmp_path / "game"
    init_project(folder)
    return folder


def one_bone(folder, grid, pivot):
    width, height = len(grid[0]), len(grid)
    (folder / "parts" / "critter.toml").write_text(
        f'[part]\nname = "critter"\nsize = [{width}, {height}]\npivot = [{pivot[0]}, {pivot[1]}]\n'
        '[legend]\nF = "cloth"\nB = "metal"\nO = "eye"\n[shape]\ngrid = ['
        + ", ".join(f'"{row}"' for row in grid) + "]\n",
        encoding="utf-8",
    )
    (folder / "rigs" / "one.toml").write_text(
        '[[bone]]\nname = "body"\nparent = ""\nposition = [16, 20]\n', encoding="utf-8"
    )
    (folder / "characters" / "critter.toml").write_text(
        '[character]\nname = "critter"\nrig = "one"\n[parts]\nbody = "critter"\n', encoding="utf-8"
    )


def materials(folder):
    project = load_project(folder / "project.toml")
    ids = material_ids(project)
    mat = part_materials(load_part(folder / "parts" / "critter.toml", project), project).mat
    return mat, ids


def on_edge(mat, ids, names=("metal", "eye")):
    padded = np.pad(mat, 1)
    empty = (padded[:-2, 1:-1] == 0) | (padded[2:, 1:-1] == 0) | (padded[1:-1, :-2] == 0) | (padded[1:-1, 2:] == 0)
    return int((np.isin(mat, [ids[n] for n in names]) & empty).sum())


def how_many(mat, ids):
    return int(np.isin(mat, [ids["metal"], ids["eye"]]).sum())


@pytest.mark.parametrize("eyes", [SPIN_45, SPIN_315])
def test_eye_on_the_edge_of_lumi_goes_back_inside(game, eyes):
    grid = BODY[:4] + eyes + BODY[8:]
    one_bone(game, grid, (7, 11))
    mat, ids = materials(game)
    assert on_edge(mat, ids) == 0
    assert how_many(mat, ids) == sum(row.count("B") + row.count("O") for row in grid)
    assert int((mat > 0).sum()) == sum(len(row.replace(".", "")) for row in grid)


def test_blade_and_hoop_stay_on_the_edge(game):
    one_bone(game, ["..F.....", "FFFBBBBB", "..F....."], (1, 1))
    mat, ids = materials(game)
    assert (mat[1, 3:] == ids["metal"]).all()
    one_bone(game, ["FFF", "BBB", "FFF"], (1, 1))
    mat, ids = materials(game)
    assert (mat[1] == ids["metal"]).all()


@pytest.mark.parametrize("degrees", [15, 45, 90, 135, 200, 315])
def test_rotated_eye_stays_inside(game, degrees):
    one_bone(game, BODY[:4] + SPIN_45 + BODY[8:], (7, 11))
    mat, ids = materials(game)
    rotated, _ = rotate_materials(mat, (7, 11), degrees, {ids["metal"], ids["eye"]})
    assert on_edge(rotated, ids) == 0
    assert how_many(rotated, ids) == how_many(mat, ids)


def test_linter_reports_a_detail_with_no_place_inside(game):
    one_bone(game, ["OF", "FF", "FF"], (0, 0))
    found = [p for p in check_pose(game, "critter").problems if p.check == "detail"]
    assert len(found) == 1 and found[0].severity == "error" and found[0].part == "body"
    assert "detail outside the silhouette" in found[0].message


def test_linter_passes_when_the_detail_fits(game):
    one_bone(game, BODY[:4] + SPIN_45 + BODY[8:], (7, 11))
    assert [p for p in check_pose(game, "critter").problems if p.check == "detail"] == []


# flicker and overlap ----------------------------------------------------------


def frame(tone, arm_at=()):
    mat = np.zeros((7, 7), dtype=np.int16)
    mat[2:5, 2:5] = 1
    tones = np.ones((7, 7), dtype=np.int8)
    tones[3, 3] = tone
    body = mat > 0
    arm = np.zeros((7, 7), dtype=bool)
    for x, y in arm_at:
        arm[y, x] = True
        mat[y, x] = 1
        body[y, x] = False
    rgba = np.zeros((7, 7, 4), dtype=np.uint8)
    return Frame(rgba, mat, tones, {"torso": body, "arm": arm}, {"torso": (3, 3)}, {})


def test_flicker_with_nothing_nearby_is_reported():
    found = check_flicker([frame(1), frame(0), frame(1)], loop=False)
    assert [(p.part, p.pixel) for p in found] == [("torso", (3, 3))]


def test_flicker_explained_by_a_part_entering_the_neighbourhood_does_not_count():
    assert check_flicker([frame(1), frame(0, arm_at=[(4, 3)]), frame(1)], loop=False) == []


def test_flicker_explained_by_a_part_leaving_does_not_count():
    arm = [(4, 4)]
    assert check_flicker([frame(1, arm), frame(0), frame(1, arm)], loop=False) == []


def test_flicker_with_a_still_part_beside_it_is_still_reported():
    arm = [(4, 3)]
    assert len(check_flicker([frame(1, arm), frame(0, arm), frame(1, arm)], loop=False)) == 1
