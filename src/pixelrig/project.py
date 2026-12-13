"""The project as a whole: create, validate, vary and export."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from pixelrig.anim import animation_states, render_animation, sheet_data
from pixelrig.export import save_json, save_spritesheet
from pixelrig.lint import CHECKS, all_names, is_other_rig
from pixelrig.loader import (
    FormatError,
    OtherRigError,
    load_animation,
    load_character,
    load_lint,
    load_part,
    load_pose,
    load_project,
    load_rig,
)

TEMPLATES = Path(__file__).parent / "templates"
TARGETS = ("love",)
_NAME = re.compile(r"[A-Za-z0-9_-]+")


def init_project(folder: str | Path) -> list[Path]:
    """Copies the template project into ``folder``. If any file already exists, writes nothing."""
    folder = Path(folder)
    copies = [(t, folder / t.relative_to(TEMPLATES)) for t in sorted(TEMPLATES.rglob("*.toml"))]
    existing = [destination for _, destination in copies if destination.exists()]
    if existing:
        raise FormatError(
            [f"{d.as_posix()}: the file already exists, expected a folder without a project" for d in existing]
        )
    for template, destination in copies:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(template.read_bytes())
    return [destination for _, destination in copies]


@dataclass(frozen=True)
class Validation:
    errors: list[str]  # "file:line: what happened, what was expected"
    checked: list[str]  # paths relative to the project


def validate(folder: str | Path) -> Validation:
    """Reads every TOML of the project and collects the errors, without stopping at the first bad file."""
    folder = Path(folder)
    errors: list[str] = []
    checked: list[str] = []

    def files(subfolder: str) -> list[Path]:
        found = sorted((folder / subfolder).glob("*.toml"))
        checked.extend(a.relative_to(folder).as_posix() for a in found)
        return found

    def note(messages: list[str]) -> None:
        errors.extend(m for m in messages if m not in errors)

    def attempt(load, *args):
        try:
            return load(*args)
        except FormatError as error:
            note(error.problems)
            return None

    checked.append("project.toml")
    project = attempt(load_project, folder / "project.toml")
    if project is None:  # without a palette there is no way to check the rest
        return Validation(errors, checked)
    for file in files("parts"):
        attempt(load_part, file, project)
    rigs = [r for r in (attempt(load_rig, a) for a in files("rigs")) if r is not None]
    for file in files("characters"):
        attempt(load_character, folder, file.stem, project)

    def fits_some_rig(load) -> None:
        """A pose or animation is valid if it fits one rig; otherwise, the errors of the closest rig."""
        failures, others = [], []
        for rig in rigs:
            try:
                load(rig)
                return
            except OtherRigError as error:
                others.append(error)
            except FormatError as error:
                failures.append(error.problems)
        if failures:
            note(min(failures, key=len))
        elif others and not (folder / "rigs" / f"{others[0].rig}.toml").is_file():
            where = others[0].problems[0].split(": the animation belongs to rig")[0]
            note([f"{where}: rig '{others[0].rig}' does not exist, expected one of: " + ", ".join(r.name for r in rigs)])

    def animation_of(name: str):
        return lambda rig: animation_states(load_animation(folder, name, rig), folder, rig)

    for file in files("poses"):
        fits_some_rig(lambda rig: load_pose(folder, file.stem, rig))
    for file in files("anims"):
        fits_some_rig(animation_of(file.stem))
    if (folder / "lint.toml").is_file():
        checked.append("lint.toml")
        attempt(load_lint, folder, CHECKS)
    return Validation(errors, checked)


def parse_colors(items: list[str]) -> dict[str, str]:
    """Turns ``["cloth=pants"]`` into ``{"cloth": "pants"}``."""
    colors = {}
    for item in items:
        material, separator, target = (piece.strip() for piece in item.partition("="))
        if not (material and separator and target):
            raise FormatError([f"--colors '{item}': expected material=material, e.g. cloth=pants"])
        colors[material] = target
    return colors


def _toml(table: str, values: dict[str, str]) -> str:
    lines = [f"[{table}]"]
    for key, value in values.items():
        key = key if _NAME.fullmatch(key) else json.dumps(key, ensure_ascii=False)
        lines.append(f"{key} = {json.dumps(value, ensure_ascii=False)}")
    return "\n".join(lines) + "\n"


def create_variation(folder: str | Path, character: str, colors: dict[str, str], name: str) -> Path:
    """Writes ``characters/<name>.toml``: the same character with other ramps in ``[colors]``."""
    folder = Path(folder)
    project = load_project(folder / "project.toml")
    source = load_character(folder, character, project)
    destination = folder / "characters" / f"{name}.toml"
    if not _NAME.fullmatch(name):
        raise FormatError([f"invalid name {name!r}, expected only unaccented letters, numbers, _ and -"])
    if destination.exists():
        raise FormatError([f"{destination.as_posix()}: character '{name}' already exists, expected a new name"])
    if not colors:
        raise FormatError(["empty colors, expected at least one material=material, e.g. cloth=pants"])
    bad = [m for pair in colors.items() for m in pair if m not in project.palette]
    if bad:
        raise FormatError(
            [
                f"colors: material '{bad[0]}' is not in the palette of {project.file.as_posix()}, "
                "expected one of: " + ", ".join(project.palette)
            ]
        )
    if source.mirrored:  # still the other side of the same source
        sections = [_toml("character", {"name": name, "mirror_of": source.mirror_of})]
    else:
        header = {"name": name, "rig": source.rig.name}
        if source.view_of:
            header["view_of"] = source.view_of
        # the part name is the file name, which may differ from [part].name
        parts = {bone: part.file.stem for bone, part in source.parts.items()}
        sections = [_toml("character", header), _toml("parts", parts)]
    sections.append(_toml("colors", {**source.colors, **colors}))
    destination.write_text(f"# variation of {character}\n" + "\n".join(sections), encoding="utf-8")
    return destination


def export(
    folder: str | Path,
    destination: str | Path,
    character: str | None = None,
    animation: str | None = None,
    target: str = "love",
) -> list[Path]:
    """Writes the spritesheet and JSON of each animation into ``destination`` (default: all combinations).

    Renders on the spot, so as not to copy an out-of-date ``output/``. Writes no game code.
    """
    folder, destination = Path(folder), Path(destination)
    if target not in TARGETS:
        raise FormatError([f"target '{target}': there is no export for it yet, expected: " + ", ".join(TARGETS)])
    project = load_project(folder / "project.toml")
    requested = character is not None and animation is not None
    combinations = [
        (c, a)
        for c in ([character] if character else all_names(folder, "characters"))
        for a in ([animation] if animation else all_names(folder, "anims"))
        if requested or not is_other_rig(folder, project, c, a)
    ]
    # render everything before writing: an error does not leave the game folder half done
    ready = [(c, a, render_animation(folder, c, a)) for c, a in combinations]
    files = []
    for c, a, r in ready:
        base = destination / f"{c}_{a}"
        files.append(save_spritesheet([f.rgba for f in r.frames], base.with_suffix(".png")))
        files.append(save_json(sheet_data(r, c, a), base.with_suffix(".json")))
    return files
