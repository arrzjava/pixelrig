import numpy as np
from PIL import Image

from pixelrig.loader import load_part, load_project
from pixelrig.render import (
    Materials,
    apply_cast_shadows,
    clean_orphans,
    compute_tones,
    fill_holes,
    finalize,
    generate_part,
    material_ids,
    part_materials,
    render_part,
    to_ascii,
)

from conftest import replace_in_file

# Colors of the example (project.toml)
HAIR_LIGHT = (0x8A, 0x50, 0x60, 255)
SKIN_SHADOW = (0xA8, 0x62, 0x4A, 255)
SKIN_BASE = (0xD9, 0x90, 0x6A, 255)


def _render(project_dir):
    project = load_project(project_dir / "project.toml")
    part = load_part(project_dir / "parts" / "head.toml", project)
    return render_part(part, project)


def _pixel(render, x, y):
    """Color of pixel (x, y) of the part grid, discounting the outline margin."""
    return tuple(render.rgba[y + render.margin, x + render.margin])


def test_light_pixel_at_the_top_left_corner_of_the_hair(project_dir):
    # (2, 0): empty above and to the left (light side), hair below and to the right.
    assert _pixel(_render(project_dir), 2, 0) == HAIR_LIGHT


def test_shadow_pixel_at_the_bottom_of_the_chin(project_dir):
    # (6, 9): empty below and to the right (side opposite to the light), skin above and to the left.
    assert _pixel(_render(project_dir), 6, 9) == SKIN_SHADOW


def test_base_tone_pixel_in_the_middle(project_dir):
    # (4, 4): every neighbour is skin.
    assert _pixel(_render(project_dir), 4, 4) == SKIN_BASE


def test_a_tie_becomes_base(project_dir):
    # (3, 9): open to the left (light) and below (shadow): 1 to 1, stays base.
    assert _pixel(_render(project_dir), 3, 9) == SKIN_BASE


def test_selective_outline_uses_the_darkened_shadow_of_the_neighbour(project_dir):
    render = _render(project_dir)
    # Above (3, 0): the neighbour is hair, shadow #3b2027 = (59, 32, 39) * 60% (integer).
    assert tuple(render.rgba[0, 3 + 1]) == (35, 19, 23, 255)
    assert render.letters[0, 4] == "#"


def test_black_outline(project_dir):
    replace_in_file(project_dir / "project.toml", 'outline = "selective"', 'outline = "black"')
    render = _render(project_dir)
    assert tuple(render.rgba[0, 4]) == (0, 0, 0, 255)


def test_no_outline_has_neither_margin_nor_outline(project_dir):
    replace_in_file(project_dir / "project.toml", 'outline = "selective"', 'outline = "none"')
    render = _render(project_dir)
    assert render.rgba.shape == (10, 10, 4)
    assert render.margin == 0
    assert tuple(render.rgba[0, 0]) == (0, 0, 0, 0)  # an empty corner stays transparent
    assert "#" not in render.letters


def test_outline_only_touches_transparent_pixels_next_to_the_figure(project_dir):
    render = _render(project_dir)
    # (0, 0) of the grid is transparent and only touches transparency diagonally: no outline.
    assert tuple(render.rgba[0 + 1, 0 + 1]) == (0, 0, 0, 0)
    # the outline never invades the figure
    assert render.letters[1 + 2, 1 + 0] == "H"


def test_changing_the_light_direction_inverts_the_tones(project_dir):
    replace_in_file(project_dir / "project.toml", 'light = "top-left"', 'light = "bottom-right"')
    render = _render(project_dir)
    hair_shadow = (0x3B, 0x20, 0x27, 255)
    assert _pixel(render, 2, 0) == hair_shadow
    assert _pixel(render, 6, 9) == (0xF2, 0xC0, 0x9B, 255)  # skin light


def test_a_neighbour_of_another_material_counts_as_filled():
    # Two materials side by side, light from the left. Only the ends (empty) get a tone:
    # [0] empty to the left: light.  [3] empty to the right: shadow.  [1] and [2] stay base,
    # even though they touch another material.
    mat = np.array([[1, 1, 2, 2]], dtype=np.int16)
    tones = compute_tones(mat, "left")
    assert tones.tolist() == [[2, 1, 1, 0]]


def test_eye_does_not_affect_the_skin_beside_it(project_dir):
    render = _render(project_dir)
    # Eyes at (3, 5) and (6, 5). The skin touching them (left, right, above, below)
    # stays base, like the rest of the middle of the face.
    for x, y in [(2, 5), (4, 5), (5, 5), (7, 5), (3, 4), (3, 6), (6, 4), (6, 6)]:
        assert _pixel(render, x, y) == SKIN_BASE, f"skin at ({x}, {y})"


def test_skin_below_the_fringe_is_in_shadow(project_dir):
    render = _render(project_dir)
    # Grid row 3: hair above all the skin. Without the cast shadow it would be base.
    for x in range(2, 8):
        assert _pixel(render, x, 3) == SKIN_SHADOW, f"skin at ({x}, 3)"
        assert render.tones[3 + render.margin, x + render.margin] == 0


def test_cast_shadow_turned_off_leaves_the_skin_base(project_dir):
    replace_in_file(project_dir / "project.toml", "casts_shadow = true", "casts_shadow = false")
    assert _pixel(_render(project_dir), 3, 3) == SKIN_BASE


def test_cast_shadow_does_not_darken_the_same_material(project_dir):
    # (4, 1) is hair with hair above and around: base tone. If the hair darkened itself,
    # it would drop to the shadow (#3b2027).
    render = _render(project_dir)
    assert _pixel(render, 4, 1) == (0x5E, 0x34, 0x40, 255)


def test_cast_shadow_darkens_one_tone_and_stops_at_shadow():
    # id 1 casts; light from the top. Column: [1, 2, 2]
    mat = np.array([[1], [2], [2]], dtype=np.int16)
    base = compute_tones(mat, "top")
    assert base.ravel().tolist() == [2, 1, 0]  # light, base, shadow (empty below)
    # [1] is below the caster: base becomes shadow. [2] does not touch the caster
    # (its upper neighbour has the same material). [0] is the caster itself.
    new = apply_cast_shadows(mat, base, "top", {1})
    assert new.ravel().tolist() == [2, 0, 0]
    # a pixel already in shadow right below the caster does not go past shadow
    two = np.array([[1], [2]], dtype=np.int16)
    already_shadow = np.array([[2], [0]], dtype=np.int8)
    assert apply_cast_shadows(two, already_shadow, "top", {1}).ravel().tolist() == [2, 0]


def test_cast_shadow_with_light_from_the_top_darkens_light_to_base():
    mat = np.array([[1], [2]], dtype=np.int16)
    tones = np.array([[2], [2]], dtype=np.int8)
    new = apply_cast_shadows(mat, tones, "top", {1})
    assert new.ravel().tolist() == [2, 1]


def test_cast_shadow_with_side_light_falls_to_the_other_side():
    # light from the left: the caster darkens the neighbour on its right
    mat = np.array([[1, 2]], dtype=np.int16)
    tones = np.array([[1, 1]], dtype=np.int8)
    assert apply_cast_shadows(mat, tones, "left", {1}).tolist() == [[1, 0]]
    assert apply_cast_shadows(mat, tones, "right", {1}).tolist() == [[1, 1]]


def test_clean_orphans_unit():
    mat = np.ones((3, 3), dtype=np.int16)
    tones = np.ones((3, 3), dtype=np.int8)
    tones[1, 1] = 2  # isolated light in the middle
    assert clean_orphans(mat, tones)[1, 1] == 1

    tones[1, 2] = 2  # now there is a light neighbour of the same material: both stay
    clean = clean_orphans(mat, tones)
    assert clean[1, 1] == 2 and clean[1, 2] == 2

    # the rule applies to shadow too
    tones = np.ones((3, 3), dtype=np.int8)
    tones[0, 0] = 0
    assert clean_orphans(mat, tones)[0, 0] == 1


def test_clean_orphans_requires_the_same_material_and_only_4_directions():
    # same tone, but different materials: neither supports the other
    mat = np.array([[1, 2]], dtype=np.int16)
    assert clean_orphans(mat, np.array([[2, 2]], dtype=np.int8)).tolist() == [[1, 1]]
    # a diagonal neighbour alone does not count
    mat = np.ones((2, 2), dtype=np.int16)
    tones = np.array([[2, 1], [1, 2]], dtype=np.int8)
    assert clean_orphans(mat, tones).tolist() == [[1, 1], [1, 1]]


def test_clean_orphans_leaves_base_and_empty_pixels_alone():
    mat = np.array([[0, 1, 0]], dtype=np.int16)
    tones = np.array([[0, 1, 2]], dtype=np.int8)  # the 0 and the 2 are on empty pixels
    assert clean_orphans(mat, tones).tolist() == [[0, 1, 2]]


def test_isolated_light_pixel_on_the_cheek_goes_back_to_base(project_dir):
    # (1, 6) is empty to the left (light), but the neighbours above and below are not light.
    assert _pixel(_render(project_dir), 1, 6) == SKIN_BASE


def test_fringe_shadow_on_the_isolated_ends_goes_back_to_base(project_dir):
    render = _render(project_dir)
    # (1, 4) and (8, 4) get the fringe's cast shadow, but have no shadow pair beside them.
    assert _pixel(render, 1, 4) == SKIN_BASE
    assert _pixel(render, 8, 4) == SKIN_BASE
    # the shadow row under the fringe (x = 2..7) stays in shadow: one pair supports the other
    assert _pixel(render, 2, 3) == SKIN_SHADOW


def test_raw_matrix_has_no_light_outline_or_color(project_dir):
    project = load_project(project_dir / "project.toml")
    part = load_part(project_dir / "parts" / "head.toml", project)
    raw = part_materials(part, project)
    # global ids, in palette order: skin=1, hair=2, cloth=3, metal=4, eye=5, pants=6, leather=7
    assert material_ids(project) == {
        "skin": 1, "hair": 2, "cloth": 3, "metal": 4, "eye": 5, "pants": 6, "leather": 7
    }
    assert raw.mat.shape == (10, 10)  # no outline margin
    assert raw.mat[0, 2] == 2  # hair
    assert raw.mat[3, 2] == 1  # skin
    assert raw.mat[5, 3] == 5  # eye
    assert raw.mat[0, 0] == 0  # empty
    assert not hasattr(raw, "rgba") and raw.tones is None


def test_finalizing_the_raw_matrix_equals_rendering_the_part(project_dir):
    project = load_project(project_dir / "project.toml")
    part = load_part(project_dir / "parts" / "head.toml", project)
    direct = render_part(part, project)
    in_two_stages = finalize(part_materials(part, project), project)
    assert np.array_equal(direct.rgba, in_two_stages.rgba)
    assert np.array_equal(direct.tones, in_two_stages.tones)


def test_ascii_shows_letter_and_tone(project_dir):
    text = to_ascii(_render(project_dir))
    rows = text.splitlines()
    assert len(rows) == 12 + 1  # 10 + a margin of 2, plus the legend line
    # first row of the image: outline above the hair (grid columns 2 to 7)
    assert rows[0] == " ".join([".."] * 3 + ["##"] * 6 + [".."] * 3)
    assert "H+" in rows[1]  # hair in light
    assert "E=" in rows[6]  # eye
    assert "legend: S=skin, H=hair, E=eye" in rows[-1]


def test_generate_part_writes_real_and_scaled_png(project_dir):
    files = generate_part(project_dir, "head")
    real = Image.open(files.png)
    scaled = Image.open(files.png_scaled)
    assert real.size == (12, 12) and real.mode == "RGBA"
    assert scaled.size == (96, 96)
    # grid pixel (4, 4) = image block (5, 5), because of the 1 pixel margin.
    # The center of the 8x8 block has exactly the pixel color (no interpolation).
    assert scaled.getpixel((5 * 8 + 4, 5 * 8 + 4)) == SKIN_BASE[:3]
    # the grid line is on the first row of each block
    assert scaled.getpixel((5 * 8 + 4, 5 * 8)) != SKIN_BASE[:3]
    assert files.png_scaled.name == "head_8x.png"


def test_fill_holes_fills_only_emptiness_surrounded_on_4_sides():
    mat = np.ones((3, 3), dtype=np.int16)
    mat[1, 1] = 0
    new, filled = fill_holes(mat)
    assert new[1, 1] == 1 and filled[1, 1]
    assert filled.sum() == 1


def test_fill_holes_uses_the_majority_material_of_the_neighbours():
    # neighbours: top 2, left 2, right 2, bottom 1 -> 2 wins
    mat = np.array([[0, 2, 0], [2, 0, 2], [0, 1, 0]], dtype=np.int16)
    assert fill_holes(mat)[0][1, 1] == 2
    # tie 1 to 1 and 2 to 2: the lowest id wins
    mat = np.array([[0, 2, 0], [1, 0, 2], [0, 1, 0]], dtype=np.int16)
    assert fill_holes(mat)[0][1, 1] == 1


def test_fill_holes_leaves_open_emptiness_alone():
    # 3 filled neighbours and 1 empty: not a hole (it is a gap, like between the legs)
    mat = np.array([[0, 1, 0], [1, 0, 1], [0, 0, 0]], dtype=np.int16)
    assert fill_holes(mat)[1].sum() == 0
    # emptiness on the grid border: outside the grid counts as empty
    mat = np.array([[0, 1, 1], [1, 1, 1]], dtype=np.int16)
    assert fill_holes(mat)[1].sum() == 0


def test_finalize_fills_the_hole_and_paints_it_with_the_material_color(project_dir):
    project = load_project(project_dir / "project.toml")
    ids = material_ids(project)
    mat = np.full((5, 5), ids["cloth"], dtype=np.int16)
    mat[2, 2] = 0
    letters = np.full((5, 5), "C", dtype="<U1")
    letters[2, 2] = "."
    raw = Materials(mat=mat, letters=letters, legend={"C": "cloth"})
    render = finalize(raw, project)
    m = render.margin
    assert render.mat[2 + m, 2 + m] == ids["cloth"]
    assert render.rgba[2 + m, 2 + m, 3] == 255
    assert render.letters[2 + m, 2 + m] == "C"


def test_fill_holes_covers_pockets_of_up_to_3_pixels_and_only_those():
    def with_pocket(cells):
        mat = np.ones((7, 7), dtype=np.int16)
        for y, x in cells:
            mat[y, x] = 0
        return mat

    one = [(3, 3)]
    two = [(3, 3), (3, 4)]
    three_in_l = [(3, 3), (3, 4), (4, 4)]
    four = [(3, 3), (3, 4), (4, 3), (4, 4)]
    for cells in (one, two, three_in_l):
        new, filled = fill_holes(with_pocket(cells))
        assert int(filled.sum()) == len(cells), cells
        assert (new > 0).all()
    new, filled = fill_holes(with_pocket(four))
    assert not filled.any() and (new == 0).sum() == 4  # 4 pixels: too big


def test_fill_holes_pocket_touching_the_border_does_not_count():
    mat = np.ones((5, 5), dtype=np.int16)
    mat[0, 2] = mat[1, 2] = 0  # gap leaving through the top border
    assert not fill_holes(mat)[1].any()


def test_fill_holes_pocket_uses_the_majority_of_the_surrounding_pixels():
    mat = np.ones((5, 6), dtype=np.int16)
    mat[:, 3:] = 2  # half 1, half 2
    mat[2, 2] = mat[2, 3] = 0  # pocket of 2: surrounded by 3 of material 1 and 3 of material 2
    mat[1, 2] = 1
    mat[3, 2] = 1
    new, _ = fill_holes(mat)
    # pocket neighbours: (1,2)=1 (3,2)=1 (2,1)=1 (2,4)=2 (1,3)=2 (3,3)=2 -> 3 to 3, the lowest id wins
    assert new[2, 2] == new[2, 3] == 1
