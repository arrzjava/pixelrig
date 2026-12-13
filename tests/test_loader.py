import pytest

from pixelrig.loader import FormatError, load_part, load_project

from conftest import replace_in_file


def _load(project_dir):
    project = load_project(project_dir / "project.toml")
    return project, project_dir / "parts" / "head.toml"


def test_loads_the_example(project_dir):
    project, file = _load(project_dir)
    part = load_part(file, project)
    assert project.light == "top-left"
    assert project.palette["skin"][1] == (0xD9, 0x90, 0x6A)
    assert project.palette["hair"][2] == (0x8A, 0x50, 0x60)  # full form, with ramp
    assert project.casting == frozenset({"hair"})  # only the hair in the example
    assert project.details == frozenset({"eye", "metal"})  # eye and buckle
    assert part.size == (10, 10)
    assert part.pivot == (5, 9)
    assert len(part.grid) == 10


def test_material_outside_the_palette_is_rejected(project_dir):
    """A legend material that is not in the palette: error with file, line and what was expected."""
    project, file = _load(project_dir)
    replace_in_file(file, 'E = "eye"', 'E = "gold"')
    with pytest.raises(FormatError) as error:
        load_part(file, project)
    message = str(error.value)
    assert "head.toml:9:" in message  # the legend line where E appears
    assert "'gold'" in message
    assert "expected one of: skin, hair, cloth, metal, eye" in message


def test_grid_with_the_wrong_width(project_dir):
    project, file = _load(project_dir)
    replace_in_file(file, '"HHSSSSSSHH"', '"HHSSSSSHH"')  # 9 characters
    with pytest.raises(FormatError) as error:
        load_part(file, project)
    message = str(error.value)
    assert "head.toml:16:" in message
    assert "grid row 4 has 9 characters, expected 10" in message


def test_grid_with_too_few_rows(project_dir):
    project, file = _load(project_dir)
    replace_in_file(file, '  "...SSSS...",\n', "")
    with pytest.raises(FormatError) as error:
        load_part(file, project)
    assert "grid has 9 rows, expected 10" in str(error.value)


def test_letter_outside_the_legend(project_dir):
    project, file = _load(project_dir)
    replace_in_file(file, '"HSSESSESSH"', '"HSSXSSESSH"')
    with pytest.raises(FormatError) as error:
        load_part(file, project)
    message = str(error.value)
    assert "head.toml:18:" in message
    assert "letter 'X'" in message
    assert "row 6" in message and "column 4" in message
    assert "expected '.' or one of: S, H, E" in message


def test_invalid_toml_points_at_the_line(project_dir):
    project, file = _load(project_dir)
    replace_in_file(file, 'name = "head"', "name = ")
    with pytest.raises(FormatError) as error:
        load_part(file, project)
    assert "head.toml:2:" in str(error.value)
    assert "invalid TOML" in str(error.value)


def test_missing_file(project_dir):
    project, _ = _load(project_dir)
    with pytest.raises(FormatError, match="file not found"):
        load_part(project_dir / "parts" / "missing.toml", project)


def test_project_with_invalid_outline(project_dir):
    replace_in_file(project_dir / "project.toml", 'outline = "selective"', 'outline = "thin"')
    with pytest.raises(FormatError) as error:
        load_project(project_dir / "project.toml")
    message = str(error.value)
    assert "project.toml:6:" in message
    assert "expected one of: none, black, selective" in message


def test_casts_shadow_defaults_to_false(project_dir):
    replace_in_file(
        project_dir / "project.toml",
        '{ ramp = ["#3b2027", "#5e3440", "#8a5060"], casts_shadow = true }',
        '["#3b2027", "#5e3440", "#8a5060"]',
    )
    project = load_project(project_dir / "project.toml")
    assert project.casting == frozenset()


def test_casts_shadow_must_be_boolean(project_dir):
    replace_in_file(project_dir / "project.toml", "casts_shadow = true", 'casts_shadow = "yes"')
    with pytest.raises(FormatError) as error:
        load_project(project_dir / "project.toml")
    message = str(error.value)
    assert "project.toml:12:" in message
    assert "expected true or false" in message


def test_material_with_unknown_key(project_dir):
    replace_in_file(project_dir / "project.toml", "casts_shadow = true", "shiny = true")
    with pytest.raises(FormatError) as error:
        load_project(project_dir / "project.toml")
    assert "unknown key 'shiny'" in str(error.value)
    assert "expected only: ramp, casts_shadow" in str(error.value)


def test_project_with_invalid_hex_color(project_dir):
    replace_in_file(project_dir / "project.toml", '"#d9906a"', '"d9906a"')
    with pytest.raises(FormatError) as error:
        load_project(project_dir / "project.toml")
    assert "project.toml:11:" in str(error.value)
    assert '"#rrggbb"' in str(error.value)


def test_detail_defaults_to_false_and_must_be_boolean(project_dir):
    replace_in_file(
        project_dir / "project.toml",
        '{ ramp = ["#14101a", "#14101a", "#14101a"], detail = true }',
        '["#14101a", "#14101a", "#14101a"]',
    )
    assert "eye" not in load_project(project_dir / "project.toml").details

    replace_in_file(project_dir / "project.toml", "detail = true", 'detail = "yes"')
    with pytest.raises(FormatError) as error:
        load_project(project_dir / "project.toml")
    assert "project.toml:14:" in str(error.value)  # the metal line
    assert "invalid detail = 'yes' in 'metal', expected true or false" in str(error.value)


def test_material_may_be_a_detail_and_cast_shadow(project_dir):
    replace_in_file(
        project_dir / "project.toml",
        'metal   = { ramp = ["#5c6670", "#9aa5ad", "#e3e8eb"], detail = true }',
        'metal   = { ramp = ["#5c6670", "#9aa5ad", "#e3e8eb"], detail = true, casts_shadow = true }',
    )
    project = load_project(project_dir / "project.toml")
    assert "metal" in project.details and "metal" in project.casting
