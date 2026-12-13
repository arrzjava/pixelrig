"""Reads and validates the project's TOML files.

Every validation error is reported as ``file:line: what happened, what was expected``, because
the reader of the message is the AI that will fix the file.
"""

from __future__ import annotations

import re
import tomllib
import traceback
from dataclasses import dataclass, replace
from pathlib import Path

Color = tuple[int, int, int]
Ramp = tuple[Color, Color, Color]  # (shadow, base, light)

OUTLINES = ("none", "black", "selective")

# Direction TOWARDS the light, as (dx, dy). In image coordinates y grows downwards.
LIGHTS: dict[str, tuple[int, int]] = {
    "top": (0, -1),
    "bottom": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
    "top-left": (-1, -1),
    "top-right": (1, -1),
    "bottom-left": (-1, 1),
    "bottom-right": (1, 1),
}

_HEX = re.compile(r"^#[0-9a-fA-F]{6}$")


class FormatError(Exception):
    """One or more problems in a project file, already formatted for reading."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("\n".join(problems))


class OtherRigError(FormatError):
    """The animation says it belongs to another rig (``[animation] rig``)."""

    def __init__(self, problems: list[str], rig: str):
        super().__init__(problems)
        self.rig = rig


def error_messages(error: BaseException) -> list[str]:
    """Any error as messages with file and reason, without a traceback (CLI and MCP)."""
    if isinstance(error, FormatError):
        return list(error.problems)
    if isinstance(error, OSError):
        where = str(error.filename or "(unknown file)").replace("\\", "/")
        return [f"{where}: {error.strerror or error}"]
    # a pixelrig bug: still report file, line and reason
    frame = traceback.extract_tb(error.__traceback__)[-1]
    return [
        f"internal pixelrig error at {Path(frame.filename).as_posix()}:{frame.lineno}: "
        f"{type(error).__name__}: {error}"
    ]


@dataclass(frozen=True)
class Project:
    name: str
    base_size: tuple[int, int]
    outline: str
    light: str
    preview_scale: int
    palette: dict[str, Ramp]
    file: Path
    # materials with casts_shadow = true: they darken the pixel of another material that sits
    # right below them, on the side opposite to the light
    casting: frozenset[str] = frozenset()
    # materials with detail = true (eye, buckle): they stay out of the majority downscale of the
    # rotation; each pixel is rotated as a point and stamped afterwards
    details: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Part:
    name: str
    size: tuple[int, int]
    pivot: tuple[int, int]
    legend: dict[str, str]  # letter -> palette material
    grid: tuple[str, ...]
    file: Path


# --------------------------------------------------------------------------
# reading and line lookup helpers
# --------------------------------------------------------------------------


def _problem(file: Path, line: int, message: str) -> str:
    return f"{file.as_posix()}:{line}: {message}"


def _read_toml(path: Path) -> tuple[dict, list[str]]:
    if not path.is_file():
        raise FormatError([f"{path.as_posix()}: file not found"])
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        line = path.read_bytes()[: e.start].count(b"\n") + 1
        raise FormatError([_problem(path, line, "the file is not UTF-8, expected UTF-8 text")]) from None
    except OSError as e:
        raise FormatError([f"{path.as_posix()}: could not be read ({e.strerror})"]) from None
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        found = re.search(r"line (\d+)", str(e))
        line = int(found.group(1)) if found else 1
        raise FormatError([_problem(path, line, f"invalid TOML: {e}")]) from e
    return data, text.splitlines()


def _section_line(lines: list[str], section: str) -> int:
    """Line (1-based) of the ``[section]`` header; 1 if it does not exist."""
    pattern = re.compile(rf"^\s*\[\s*{re.escape(section)}\s*\]")
    for i, text in enumerate(lines):
        if pattern.match(text):
            return i + 1
    return 1


def _key_line(lines: list[str], key: str, section: str | None = None) -> int:
    """Line (1-based) of ``key =``, searching after the section header."""
    start = _section_line(lines, section) - 1 if section else 0
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=")
    for i in range(start, len(lines)):
        if pattern.match(lines[i]):
            return i + 1
    return start + 1


def _grid_lines(lines: list[str]) -> list[int]:
    """Line number (1-based) of each string inside ``grid = [ ... ]``."""
    start = _key_line(lines, "grid", "shape") - 1
    pattern = re.compile(r"^\s*([\"'])(.*?)\1\s*,?")
    found: list[int] = []
    for i in range(start + 1, len(lines)):
        if pattern.match(lines[i]):
            found.append(i + 1)
        elif lines[i].strip().startswith("]"):
            break
    return found


def _section(data: dict, name: str, file: Path, errors: list[str]) -> dict:
    value = data.get(name)
    if not isinstance(value, dict):
        errors.append(_problem(file, 1, f"section [{name}] is missing"))
        return {}
    return value


def _positive_pair(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in value)
    )


def _hex_to_color(text: str) -> Color:
    return (int(text[1:3], 16), int(text[3:5], 16), int(text[5:7], 16))


# --------------------------------------------------------------------------
# project.toml
# --------------------------------------------------------------------------


def load_project(path: str | Path) -> Project:
    path = Path(path)
    data, lines = _read_toml(path)
    errors: list[str] = []

    proj = _section(data, "project", path, errors)
    style = _section(data, "style", path, errors)
    pal = _section(data, "palette", path, errors)

    size = proj.get("base_size")
    if not _positive_pair(size):
        errors.append(
            _problem(
                path,
                _key_line(lines, "base_size", "project"),
                f"invalid base_size = {size!r}, expected [width, height] "
                "with positive integers, e.g. [32, 32]",
            )
        )
        size = [1, 1]

    outline = style.get("outline", "selective")
    if outline not in OUTLINES:
        errors.append(
            _problem(
                path,
                _key_line(lines, "outline", "style"),
                f"invalid outline = {outline!r}, expected one of: " + ", ".join(OUTLINES),
            )
        )

    light = style.get("light", "top-left")
    if not isinstance(light, str) or light not in LIGHTS:
        errors.append(
            _problem(
                path,
                _key_line(lines, "light", "style"),
                f"invalid light = {light!r}, expected one of: " + ", ".join(LIGHTS),
            )
        )

    scale = style.get("preview_scale", 8)
    if not isinstance(scale, int) or isinstance(scale, bool) or scale < 1:
        errors.append(
            _problem(
                path,
                _key_line(lines, "preview_scale", "style"),
                f"invalid preview_scale = {scale!r}, expected an integer >= 1",
            )
        )
        scale = 8

    palette: dict[str, Ramp] = {}
    casting: set[str] = set()
    details: set[str] = set()
    for material, ramp in pal.items():
        line = _key_line(lines, material, "palette")
        # full form: hair = { ramp = [...], casts_shadow = true }
        if isinstance(ramp, dict):
            unknown = sorted(set(ramp) - {"ramp", "casts_shadow", "detail"})
            if unknown:
                errors.append(
                    _problem(
                        path,
                        line,
                        f"material '{material}' has the unknown key "
                        f"'{unknown[0]}', expected only: ramp, casts_shadow, detail",
                    )
                )
                continue
            flag = ramp.get("casts_shadow", False)
            if not isinstance(flag, bool):
                errors.append(
                    _problem(
                        path,
                        line,
                        f"invalid casts_shadow = {flag!r} in '{material}', expected true or false",
                    )
                )
                continue
            detail = ramp.get("detail", False)
            if not isinstance(detail, bool):
                errors.append(
                    _problem(
                        path,
                        line,
                        f"invalid detail = {detail!r} in '{material}', expected true or false",
                    )
                )
                continue
            if "ramp" not in ramp:
                errors.append(
                    _problem(
                        path,
                        line,
                        f"material '{material}' has no ramp key, expected "
                        '{ ramp = ["#shadow", "#base", "#light"], casts_shadow = true }',
                    )
                )
                continue
            if flag:
                casting.add(material)
            if detail:
                details.add(material)
            ramp = ramp["ramp"]
        if not (isinstance(ramp, list) and len(ramp) == 3):
            errors.append(
                _problem(
                    path,
                    line,
                    f"invalid ramp '{material}', expected a list [shadow, base, light] "
                    'with 3 colors, e.g. ["#a8624a", "#d9906a", "#f2c09b"]',
                )
            )
            continue
        bad = [c for c in ramp if not (isinstance(c, str) and _HEX.match(c))]
        if bad:
            errors.append(
                _problem(
                    path,
                    line,
                    f"ramp '{material}' has an invalid color {bad[0]!r}, expected \"#rrggbb\"",
                )
            )
            continue
        palette[material] = tuple(_hex_to_color(c) for c in ramp)  # type: ignore[assignment]

    if not pal and "palette" in data:
        errors.append(_problem(path, _section_line(lines, "palette"), "[palette] is empty"))

    if errors:
        raise FormatError(errors)

    return Project(
        name=str(proj.get("name", "")),
        base_size=(size[0], size[1]),
        outline=outline,
        light=light,
        preview_scale=scale,
        palette=palette,
        file=path,
        casting=frozenset(casting & set(palette)),
        details=frozenset(details & set(palette)),
    )


# --------------------------------------------------------------------------
# parts/<name>.toml
# --------------------------------------------------------------------------


def load_part(path: str | Path, project: Project) -> Part:
    path = Path(path)
    data, lines = _read_toml(path)
    errors: list[str] = []

    sec_part = _section(data, "part", path, errors)
    sec_legend = _section(data, "legend", path, errors)
    sec_shape = _section(data, "shape", path, errors)

    name = sec_part.get("name")
    if not isinstance(name, str) or not name:
        errors.append(
            _problem(
                path,
                _key_line(lines, "name", "part"),
                f"invalid name = {name!r}, expected a non-empty string",
            )
        )
        name = path.stem

    size = sec_part.get("size")
    if not _positive_pair(size):
        errors.append(
            _problem(
                path,
                _key_line(lines, "size", "part"),
                f"invalid size = {size!r}, expected [width, height] "
                "with positive integers, e.g. [10, 10]",
            )
        )
        size = None

    pivot = sec_part.get("pivot")
    if not (
        isinstance(pivot, list)
        and len(pivot) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) for v in pivot)
    ):
        errors.append(
            _problem(
                path,
                _key_line(lines, "pivot", "part"),
                f"invalid pivot = {pivot!r}, expected [x, y] with integers, e.g. [5, 9]",
            )
        )
        pivot = None
    elif size is not None and not (0 <= pivot[0] < size[0] and 0 <= pivot[1] < size[1]):
        errors.append(
            _problem(
                path,
                _key_line(lines, "pivot", "part"),
                f"pivot = {pivot} is outside the part, expected 0 <= x < {size[0]} "
                f"and 0 <= y < {size[1]}",
            )
        )

    # legend: letter -> material, and the material must be in the palette
    legend: dict[str, str] = {}
    for letter, material in sec_legend.items():
        line = _key_line(lines, letter, "legend")
        if len(letter) != 1 or letter == ".":
            errors.append(
                _problem(
                    path,
                    line,
                    f"invalid letter '{letter}' in the legend, expected a single "
                    "character other than '.' (which is transparent)",
                )
            )
            continue
        if not isinstance(material, str) or material not in project.palette:
            available = ", ".join(project.palette)
            errors.append(
                _problem(
                    path,
                    line,
                    f"material {material!r} of letter '{letter}' is not in the "
                    f"palette of {project.file.as_posix()}, expected one of: {available}",
                )
            )
            continue
        legend[letter] = material

    # grid: dimensions and letters
    grid = sec_shape.get("grid")
    if not (isinstance(grid, list) and grid and all(isinstance(g, str) for g in grid)):
        errors.append(
            _problem(
                path,
                _key_line(lines, "grid", "shape"),
                "missing or invalid grid, expected a list of strings, one per row of the part",
            )
        )
        grid = None

    if grid is not None:
        numbers = _grid_lines(lines)
        base = _key_line(lines, "grid", "shape")

        def where(i: int) -> int:
            return numbers[i] if i < len(numbers) else base

        if size is not None:
            width, height = size
            if len(grid) != height:
                errors.append(
                    _problem(
                        path,
                        base,
                        f"grid has {len(grid)} rows, expected {height} "
                        f"(size = [{width}, {height}])",
                    )
                )
            for i, row in enumerate(grid):
                if len(row) != width:
                    errors.append(
                        _problem(
                            path,
                            where(i),
                            f"grid row {i + 1} has {len(row)} characters, expected {width}",
                        )
                    )
        for i, row in enumerate(grid):
            for x, c in enumerate(row):
                if c != "." and c not in sec_legend:
                    errors.append(
                        _problem(
                            path,
                            where(i),
                            f"letter '{c}' (grid row {i + 1}, column {x + 1}) is not "
                            "in the [legend], expected '.' or one of: "
                            + (", ".join(sec_legend) or "(empty legend)"),
                        )
                    )
                    break  # one per row is enough

    if errors:
        raise FormatError(errors)

    return Part(
        name=name,
        size=(size[0], size[1]),
        pivot=(pivot[0], pivot[1]),
        legend=legend,
        grid=tuple(grid),
        file=path,
    )


# --------------------------------------------------------------------------
# rigs/<name>.toml
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Bone:
    name: str
    parent: str  # "" for the root
    position: tuple[int, int]  # relative to the parent's pivot; for the root, absolute in the frame
    z: int  # higher draws on top; negative is behind the body
    # False: follows the parent's position but not its angle (rotates only by its own angle)
    inherits_rotation: bool = True


@dataclass(frozen=True)
class Rig:
    name: str
    bones: dict[str, Bone]  # in file order
    root: str
    order: tuple[str, ...]  # every parent comes before its children
    file: Path


def _header_lines(lines: list[str], table: str) -> list[int]:
    """Lines (1-based) of each ``[[table]]``, in file order."""
    pattern = re.compile(rf"^\s*\[\[\s*{re.escape(table)}\s*\]\]")
    return [i + 1 for i, text in enumerate(lines) if pattern.match(text)]


def _key_line_from(lines: list[str], key: str, start: int) -> int:
    """Line (1-based) of ``key =``, searching from line ``start`` (1-based)."""
    pattern = re.compile(rf"^\s*{re.escape(key)}\s*=")
    for i in range(start - 1, len(lines)):
        if i >= start and lines[i].lstrip().startswith("[["):
            break
        if pattern.match(lines[i]):
            return i + 1
    return start


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def load_rig(path: str | Path) -> Rig:
    path = Path(path)
    data, lines = _read_toml(path)
    errors: list[str] = []

    raw_bones = data.get("bone")
    if not isinstance(raw_bones, list) or not raw_bones:
        raise FormatError(
            [_problem(path, 1, "at least one [[bone]] is required, expected name, parent, position and z")]
        )
    headers = _header_lines(lines, "bone")

    bones: dict[str, Bone] = {}
    where: dict[str, int] = {}
    where_parent: dict[str, int] = {}
    where_name: dict[str, int] = {}
    if not all(isinstance(b, dict) for b in raw_bones):
        line = next((i + 1 for i, t in enumerate(lines) if "bone" in t.split("#")[0]), 1)
        raise FormatError([*errors, _problem(path, line, "invalid bone, expected [[bone]] blocks")])
    for i, raw in enumerate(raw_bones):
        start = headers[i] if i < len(headers) else 1

        def line_of(key: str) -> int:
            return _key_line_from(lines, key, start)

        name = raw.get("name")
        if not isinstance(name, str) or not name:
            errors.append(
                _problem(path, line_of("name"), f"invalid name = {name!r}, expected a non-empty string")
            )
            continue
        if name in bones:
            errors.append(
                _problem(
                    path,
                    line_of("name"),
                    f"repeated bone '{name}', expected unique names (first seen on line {where_name[name]})",
                )
            )
            continue
        parent = raw.get("parent", "")
        if not isinstance(parent, str):
            errors.append(
                _problem(
                    path,
                    line_of("parent"),
                    f"invalid parent = {parent!r} in '{name}', expected the name of a bone or \"\" for the root",
                )
            )
            parent = ""
        position = raw.get("position")
        if not (isinstance(position, list) and len(position) == 2 and all(_is_int(v) for v in position)):
            errors.append(
                _problem(
                    path,
                    line_of("position"),
                    f"invalid position = {position!r} in '{name}', expected [x, y] with integers "
                    "(whole pixels), e.g. [0, -8]",
                )
            )
            position = [0, 0]
        z = raw.get("z", 0)
        if not _is_int(z):
            errors.append(
                _problem(path, line_of("z"), f"invalid z = {z!r} in '{name}', expected an integer")
            )
            z = 0
        inherits = raw.get("inherits_rotation", True)
        if not isinstance(inherits, bool):
            errors.append(
                _problem(
                    path,
                    line_of("inherits_rotation"),
                    f"invalid inherits_rotation = {inherits!r} in '{name}', expected true or false",
                )
            )
            inherits = True
        bones[name] = Bone(
            name=name, parent=parent, position=(position[0], position[1]), z=z, inherits_rotation=inherits
        )
        where[name] = start
        where_parent[name] = line_of("parent")
        where_name[name] = line_of("name")

    for bone in bones.values():
        if bone.parent and bone.parent not in bones:
            errors.append(
                _problem(
                    path,
                    where_parent[bone.name],
                    f"parent '{bone.parent}' of '{bone.name}' does not exist, expected one of: "
                    + ", ".join(n for n in bones if n != bone.name),
                )
            )

    roots = [b.name for b in bones.values() if not b.parent]
    if len(roots) == 0 and not errors:
        errors.append(_problem(path, 1, 'no root bone, expected exactly one with parent = ""'))
    elif len(roots) > 1:
        errors.append(
            _problem(
                path,
                where[roots[1]],
                f"more than one root bone ({', '.join(roots)}), expected exactly one with parent = \"\"",
            )
        )

    order: list[str] = []
    if len(roots) == 1 and not errors:
        children: dict[str, list[str]] = {n: [] for n in bones}
        for b in bones.values():
            if b.parent:
                children[b.parent].append(b.name)
        queue = [roots[0]]
        while queue:
            current = queue.pop(0)
            order.append(current)
            queue.extend(children[current])
        for name in bones:
            if name not in order:
                errors.append(
                    _problem(
                        path,
                        where[name],
                        f"bone '{name}' does not reach the root '{roots[0]}' (parent cycle), "
                        "expected the chain of parents to end at the root",
                    )
                )

    if errors:
        raise FormatError(errors)
    return Rig(name=path.stem, bones=bones, root=roots[0], order=tuple(order), file=path)


# --------------------------------------------------------------------------
# characters/<name>.toml and poses/<name>.toml
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Character:
    name: str
    rig: Rig
    parts: dict[str, Part]  # bone -> part drawn on it
    colors: dict[str, str]  # part material -> palette material that replaces it
    file: Path  # the file that has [parts]: for a mirror, the source character's file
    mirror_of: str | None = None  # this is the other side of that character
    view_of: str | None = None  # this is another view of that character (proportions are compared)

    @property
    def mirrored(self) -> bool:
        return self.mirror_of is not None


def part_line(character: Character, bone: str) -> int:
    """Line of ``<bone> = ...`` in the character file, for error messages."""
    _, lines = _read_toml(character.file)
    return _key_line(lines, bone, "parts")


def load_character(folder: str | Path, name: str, project: Project) -> Character:
    folder = Path(folder)
    path = folder / "characters" / f"{name}.toml"
    data, lines = _read_toml(path)
    errors: list[str] = []

    sec = _section(data, "character", path, errors)
    if "mirror_of" in sec:
        return _load_mirror(folder, name, project, path, data, lines)
    view_of = sec.get("view_of")
    if view_of is not None and not (
        isinstance(view_of, str) and (folder / "characters" / f"{view_of}.toml").is_file()
    ):
        errors.append(
            _problem(
                path,
                _key_line(lines, "view_of", "character"),
                f"invalid view_of = {view_of!r}, expected the name of a file in characters/",
            )
        )
    sec_parts = _section(data, "parts", path, errors)
    sec_colors = data.get("colors", {})
    if not isinstance(sec_colors, dict):
        errors.append(_problem(path, _section_line(lines, "colors"), "[colors] must be a table"))
        sec_colors = {}

    rig_name = sec.get("rig")
    if not isinstance(rig_name, str) or not rig_name:
        errors.append(
            _problem(
                path,
                _key_line(lines, "rig", "character"),
                f"invalid rig = {rig_name!r}, expected the name of a file in rigs/, e.g. \"humanoid\"",
            )
        )
        raise FormatError(errors)
    rig_path = folder / "rigs" / f"{rig_name}.toml"
    if not rig_path.is_file():
        errors.append(
            _problem(
                path,
                _key_line(lines, "rig", "character"),
                f"rig '{rig_name}' not found, expected the file {rig_path.as_posix()}",
            )
        )
        raise FormatError(errors)
    rig = load_rig(rig_path)

    parts: dict[str, Part] = {}
    loaded: dict[str, Part] = {}
    for bone, part_name in sec_parts.items():
        line = _key_line(lines, bone, "parts")
        if bone not in rig.bones:
            errors.append(
                _problem(
                    path,
                    line,
                    f"bone '{bone}' is not in the rig '{rig_name}', expected one of: "
                    + ", ".join(rig.bones),
                )
            )
            continue
        if not isinstance(part_name, str) or not part_name:
            errors.append(
                _problem(
                    path,
                    line,
                    f"invalid part {part_name!r} for bone '{bone}', expected the name of a "
                    "file in parts/, e.g. \"arm\"",
                )
            )
            continue
        if part_name not in loaded:
            part_path = folder / "parts" / f"{part_name}.toml"
            if not part_path.is_file():
                errors.append(
                    _problem(
                        path,
                        line,
                        f"part '{part_name}' of bone '{bone}' not found, expected the "
                        f"file {part_path.as_posix()}",
                    )
                )
                continue
            try:
                loaded[part_name] = load_part(part_path, project)
            except FormatError as e:
                errors.extend(e.problems)
                continue
        parts[bone] = loaded[part_name]
    if not sec_parts and "parts" in data:
        errors.append(_problem(path, _section_line(lines, "parts"), "[parts] is empty"))

    colors = _read_colors(sec_colors, project, path, lines, errors)
    if errors:
        raise FormatError(errors)
    return Character(
        name=str(sec.get("name", name)), rig=rig, parts=parts, colors=colors, file=path,
        view_of=view_of,
    )


def _read_colors(
    sec_colors: dict, project: Project, path: Path, lines: list[str], errors: list[str]
) -> dict[str, str]:
    colors: dict[str, str] = {}
    for material, target in sec_colors.items():
        line = _key_line(lines, material, "colors")
        if material not in project.palette or target not in project.palette:
            errors.append(
                _problem(
                    path,
                    line,
                    f"colors: invalid {material} = {target!r}, expected materials from the palette of "
                    f"{project.file.as_posix()}: " + ", ".join(project.palette),
                )
            )
            continue
        colors[material] = target
    return colors


def _load_mirror(
    folder: Path, name: str, project: Project, path: Path, data: dict, lines: list[str]
) -> Character:
    """``mirror_of = "x"``: the rig and parts of x, flipped. Only ``name`` and ``[colors]`` are read here."""
    sec = data["character"]
    source = sec["mirror_of"]
    line = _key_line(lines, "mirror_of", "character")

    def fail(message: str, where: int = line):
        raise FormatError([_problem(path, where, message)])

    for key in ("rig", "view_of"):
        if key in sec:
            fail(f"a mirror takes no {key}: it comes from mirror_of", _key_line(lines, key, "character"))
    if "parts" in data:
        fail("a mirror takes no [parts]: they come from mirror_of", _section_line(lines, "parts"))
    origin = folder / "characters" / f"{source}.toml"
    if not isinstance(source, str) or not origin.is_file():
        fail(f"invalid mirror_of = {source!r}, expected the name of a file in characters/")
    if "mirror_of" in _read_toml(origin)[0].get("character", {}):
        fail(f"'{source}' is already a mirror: there is no mirror of a mirror, expected the source character")
    base = load_character(folder, source, project)
    errors: list[str] = []
    colors = _read_colors(data.get("colors", {}), project, path, lines, errors)
    if errors:
        raise FormatError(errors)
    return replace(base, name=str(sec.get("name", name)), colors={**base.colors, **colors}, mirror_of=source)


def load_pose(folder: str | Path, name: str, rig: Rig) -> dict[str, float]:
    """Angles in degrees per bone, from ``poses/<name>.toml`` (bones not listed stay at 0)."""
    path = Path(folder) / "poses" / f"{name}.toml"
    if not path.is_file():
        raise FormatError(
            [f"{path.as_posix()}: pose '{name}' not found, expected the file poses/{name}.toml"]
        )
    data, lines = _read_toml(path)
    errors: list[str] = []
    bones = data.get("bones", {})
    if not isinstance(bones, dict):
        raise FormatError([_problem(path, _section_line(lines, "bones"), "[bones] must be a table")])
    pose: dict[str, float] = {}
    for bone, degrees in bones.items():
        line = _key_line(lines, bone, "bones")
        if bone not in rig.bones:
            errors.append(
                _problem(
                    path,
                    line,
                    f"bone '{bone}' is not in the rig '{rig.name}', expected one of: " + ", ".join(rig.bones),
                )
            )
        elif not isinstance(degrees, (int, float)) or isinstance(degrees, bool):
            errors.append(
                _problem(path, line, f"invalid {bone} = {degrees!r}, expected a number in degrees")
            )
        else:
            pose[bone] = float(degrees)
    if errors:
        raise FormatError(errors)
    return pose


# --------------------------------------------------------------------------
# anims/<name>.toml
# --------------------------------------------------------------------------

INTERPOLATIONS = ("linear", "smooth", "step")
_KEY_FIELDS = ("frame", "bones", "pos", "z", "swap", "hold", "pose", "interpolation")


@dataclass(frozen=True)
class Key:
    frame: int
    bones: dict[str, float]  # angle in degrees per bone (added to the base pose)
    pos: dict[str, tuple[int, int]]  # offset in pixels per bone (added to the rig position)
    z: dict[str, int]  # z of a bone, only while this key applies
    swap: dict[str, str]  # bone -> part drawn on it, only while this key applies
    hold: int = 0  # extra frames during which this key's values stay still
    pose: str | None = None  # base pose of this key (default: the animation's)
    interpolation: str | None = None  # mode of the segment starting at this key (default: the animation's)
    line: int = 1  # line of the [[key]] in the file, for error messages


@dataclass(frozen=True)
class Animation:
    name: str
    frames: int
    fps: float
    loop: bool
    interpolation: str
    pose: str  # base pose: poses/<pose>.toml
    keys: tuple[Key, ...]  # sorted by frame; there is always one at frame 0
    file: Path
    rig: str | None = None  # if set, the animation only applies to that rig


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def load_animation(folder: str | Path, name: str, rig: Rig) -> Animation:
    folder = Path(folder)
    path = folder / "anims" / f"{name}.toml"
    data, lines = _read_toml(path)
    errors: list[str] = []

    sec = _section(data, "animation", path, errors)

    def sec_line(key: str) -> int:
        return _key_line(lines, key, "animation")

    of_rig = sec.get("rig")
    if of_rig is not None and of_rig != rig.name:
        raise OtherRigError(
            [_problem(path, sec_line("rig"), f"the animation belongs to rig '{of_rig}', expected a character of that rig (this one is '{rig.name}')")],
            str(of_rig),
        )

    frames = sec.get("frames")
    if not _is_int(frames) or frames < 1:
        errors.append(
            _problem(path, sec_line("frames"), f"invalid frames = {frames!r}, expected an integer >= 1")
        )
        frames = 1
    fps = sec.get("fps")
    if not _is_number(fps) or fps <= 0:
        errors.append(_problem(path, sec_line("fps"), f"invalid fps = {fps!r}, expected a number > 0"))
        fps = 1
    loop = sec.get("loop", True)
    if not isinstance(loop, bool):
        errors.append(_problem(path, sec_line("loop"), f"invalid loop = {loop!r}, expected true or false"))
        loop = True
    interpolation = sec.get("interpolation", "linear")
    if interpolation not in INTERPOLATIONS:
        errors.append(
            _problem(
                path,
                sec_line("interpolation"),
                f"invalid interpolation = {interpolation!r}, expected one of: " + ", ".join(INTERPOLATIONS),
            )
        )
        interpolation = "linear"
    base_pose = sec.get("pose", "idle")
    if not isinstance(base_pose, str) or not base_pose:
        errors.append(_problem(path, sec_line("pose"), f"invalid pose = {base_pose!r}, expected the name of a file in poses/"))
        base_pose = "idle"

    raw_keys = data.get("key")
    if not isinstance(raw_keys, list) or not raw_keys:
        errors.append(_problem(path, 1, "at least one [[key]] is required, expected frame and the bones that move"))
        raise FormatError(errors)
    headers = _header_lines(lines, "key")

    keys: list[Key] = []
    where: dict[int, int] = {}
    for i, raw in enumerate(raw_keys):
        start = headers[i] if i < len(headers) else 1
        if not isinstance(raw, dict):
            errors.append(_problem(path, start, f"invalid key = {raw!r}, expected [[key]] blocks"))
            continue

        def line_of(key: str) -> int:
            return _key_line_from(lines, key, start)

        for field in raw:
            if field not in _KEY_FIELDS:
                errors.append(
                    _problem(
                        path,
                        line_of(field),
                        f"unknown field '{field}' in the key, expected one of: " + ", ".join(_KEY_FIELDS),
                    )
                )
        frame = raw.get("frame")
        if not _is_int(frame) or not 0 <= frame < frames:
            errors.append(
                _problem(
                    path,
                    line_of("frame"),
                    f"invalid frame = {frame!r}, expected an integer from 0 to {frames - 1} "
                    f"(the animation has {frames} frames)",
                )
            )
            continue
        if frame in where:
            errors.append(
                _problem(
                    path,
                    line_of("frame"),
                    f"there is already a key at frame {frame} (line {where[frame]}), expected one frame per key",
                )
            )
            continue
        where[frame] = line_of("frame")

        def table(field: str) -> dict:
            value = raw.get(field, {})
            if not isinstance(value, dict):
                errors.append(
                    _problem(path, line_of(field), f"{field} must be a table, e.g. {field} = {{ torso = ... }}")
                )
                return {}
            for bone in value:
                if bone not in rig.bones:
                    errors.append(
                        _problem(
                            path,
                            line_of(field),
                            f"{field}: bone '{bone}' is not in the rig '{rig.name}', expected one of: "
                            + ", ".join(rig.bones),
                        )
                    )
            return {b: v for b, v in value.items() if b in rig.bones}

        bones: dict[str, float] = {}
        for bone, degrees in table("bones").items():
            if not _is_number(degrees):
                errors.append(_problem(path, line_of("bones"), f"bones: invalid {bone} = {degrees!r}, expected a number in degrees"))
            else:
                bones[bone] = float(degrees)
        pos: dict[str, tuple[int, int]] = {}
        for bone, pair in table("pos").items():
            if not (isinstance(pair, list) and len(pair) == 2 and all(_is_number(v) for v in pair)):
                errors.append(
                    _problem(
                        path,
                        line_of("pos"),
                        f"pos: invalid {bone} = {pair!r}, expected [x, y] in pixels, e.g. {bone} = [0, 1]",
                    )
                )
            else:
                pos[bone] = (pair[0], pair[1])  # may be fractional only in keys; rounded when interpolating
        z: dict[str, int] = {}
        for bone, value in table("z").items():
            if not _is_int(value):
                errors.append(_problem(path, line_of("z"), f"z: invalid {bone} = {value!r}, expected an integer"))
            else:
                z[bone] = value
        swap: dict[str, str] = {}
        for bone, part in table("swap").items():
            part_path = folder / "parts" / f"{part}.toml" if isinstance(part, str) else None
            if part_path is None or not part_path.is_file():
                errors.append(
                    _problem(
                        path,
                        line_of("swap"),
                        f"swap: part {part!r} of bone '{bone}' not found, expected the file "
                        f"{(folder / 'parts').as_posix()}/<name>.toml",
                    )
                )
            else:
                swap[bone] = part
        hold = raw.get("hold", 0)
        if not _is_int(hold) or hold < 0 or frame + hold > frames - 1:
            errors.append(
                _problem(
                    path,
                    line_of("hold"),
                    f"invalid hold = {hold!r}, expected an integer from 0 to {frames - 1 - frame} "
                    f"(the key is at frame {frame} of {frames})",
                )
            )
            hold = 0
        pose = raw.get("pose")
        if pose is not None and (not isinstance(pose, str) or not pose):
            errors.append(_problem(path, line_of("pose"), f"invalid pose = {pose!r}, expected the name of a file in poses/"))
            pose = None
        mode = raw.get("interpolation")
        if mode is not None and mode not in INTERPOLATIONS:
            errors.append(
                _problem(
                    path,
                    line_of("interpolation"),
                    f"invalid interpolation = {mode!r}, expected one of: " + ", ".join(INTERPOLATIONS),
                )
            )
            mode = None
        keys.append(Key(frame, bones, pos, z, swap, hold, pose, mode, start))

    keys.sort(key=lambda k: k.frame)
    for current, following in zip(keys, keys[1:]):
        if current.frame + current.hold >= following.frame:
            errors.append(
                _problem(
                    path,
                    where[current.frame],
                    f"the key at frame {current.frame} holds until frame {current.frame + current.hold}, "
                    f"but the next key is at frame {following.frame}, expected hold <= {following.frame - current.frame - 1}",
                )
            )
    if errors:
        raise FormatError(errors)
    if not keys or keys[0].frame != 0:
        keys.insert(0, Key(0, {}, {}, {}, {}))  # no key at frame 0: start at the base pose
    return Animation(
        name=name,
        frames=frames,
        fps=float(fps),
        loop=loop,
        interpolation=interpolation,
        pose=base_pose,
        keys=tuple(keys),
        file=path,
        rig=of_rig,
    )


# --------------------------------------------------------------------------
# lint.toml: accepted warnings
# --------------------------------------------------------------------------

_ACCEPT_FIELDS = ("check", "character", "animation", "frame", "part", "pixel", "reason")


@dataclass(frozen=True)
class Accept:
    """An accepted warning. An empty field (None) matches any value."""

    check: str
    character: str | None = None
    animation: str | None = None
    frame: int | None = None
    part: str | None = None
    pixel: tuple[int, int] | None = None
    reason: str = ""
    line: int = 1


def load_lint(folder: str | Path, checks: tuple[str, ...]) -> list[Accept]:
    """Reads ``lint.toml`` (optional). ``checks`` are the names the linter knows."""
    path = Path(folder) / "lint.toml"
    if not path.is_file():
        return []
    data, lines = _read_toml(path)
    errors: list[str] = []
    for key in data:
        if key != "accept":
            line = next((i + 1 for i, t in enumerate(lines) if key in t), 1)
            errors.append(_problem(path, line, f"unknown '{key}', expected [[accept]]"))
    headers = _header_lines(lines, "accept")
    accepts: list[Accept] = []
    raw_accepts = data.get("accept", [])
    if not isinstance(raw_accepts, list) or not all(isinstance(a, dict) for a in raw_accepts):
        line = next((i + 1 for i, t in enumerate(lines) if "accept" in t.split("#")[0]), 1)
        raise FormatError([*errors, _problem(path, line, "invalid accept, expected [[accept]] (double brackets)")])
    for i, raw in enumerate(raw_accepts):
        start = headers[i] if i < len(headers) else 1

        def fail(field: str, message: str) -> None:
            errors.append(_problem(path, _key_line_from(lines, field, start), message))

        for field in raw:
            if field not in _ACCEPT_FIELDS:
                fail(field, f"unknown field '{field}', expected one of: " + ", ".join(_ACCEPT_FIELDS))
        check = raw.get("check")
        if check is None:
            fail("check", "check is missing, expected one of: " + ", ".join(checks))
            continue
        if "part" not in raw:
            fail("part", "part is missing, expected the bone name: every entry names the check and the part")
        if check not in checks:
            fail("check", f"invalid check = {check!r}, expected one of: " + ", ".join(checks))
        for field in ("character", "animation", "part", "reason"):
            if field in raw and not isinstance(raw[field], str):
                fail(field, f"invalid {field} = {raw[field]!r}, expected a string")
        frame = raw.get("frame")
        if frame is not None and not _is_int(frame):
            fail("frame", f"invalid frame = {frame!r}, expected an integer")
        pixel = raw.get("pixel")
        if pixel is not None and not (isinstance(pixel, list) and len(pixel) == 2 and all(map(_is_int, pixel))):
            fail("pixel", f"invalid pixel = {pixel!r}, expected [x, y] in frame pixels")
            pixel = None
        accepts.append(
            Accept(
                check, raw.get("character"), raw.get("animation"), frame, raw.get("part"),
                tuple(pixel) if pixel else None, raw.get("reason", ""), start,
            )
        )
    if errors:
        raise FormatError(errors)
    return accepts
