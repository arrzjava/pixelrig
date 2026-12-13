"""Linter: the animation errors that can be measured.

Each check is a function over the frames rendered in memory (material matrix, tones, image and
the mask of each part) and returns ``Problem``s with severity, frame, part and coordinate. The
spritesheet in ``output/`` has its own check (``sheet``). A check that could not run is reported
as "did not run", never as passed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image

from pixelrig.anim import RenderedAnimation, frames_ascii, loop_jump, render_animation
from pixelrig.export import save_json, save_review, save_spritesheet
from pixelrig.loader import (
    Accept,
    Character,
    FormatError,
    OtherRigError,
    Part,
    Project,
    load_animation,
    load_character,
    load_lint,
    load_part,
    load_project,
)
from pixelrig.render import (
    TONE_SHADOW,
    _darken,
    fill_holes,
    inner_details,
    interior,
    material_ids,
    part_materials,
    render_part,
)
from pixelrig.rig import ROTATION_THRESHOLD, DoesNotFitError, forward_kinematics, render_pose, rotate_vector

CHECKS = (
    "palette", "size", "silhouette", "orphans", "outline", "loop", "bounds", "flicker", "sheet",
    "proportions", "detail",
)


@dataclass(frozen=True)
class Problem:
    check: str
    severity: str  # "error" or "warning"
    frame: int
    part: str  # bone
    pixel: tuple[int, int]
    message: str
    character: str = ""
    animation: str = ""


@dataclass(frozen=True)
class Frame:
    """What the linter looks at in a frame."""

    rgba: np.ndarray
    mat: np.ndarray
    tones: np.ndarray
    masks: dict[str, np.ndarray]  # bone -> part pixels, in draw order
    anchors: dict[str, tuple[int, int]]  # bone -> where the part's pivot is in the frame
    angles: dict[str, float]
    swapped: frozenset[str] = frozenset()  # bones with a swapped part on this frame
    base: dict[str, int] = field(default_factory=dict)  # bone -> pixels of the character's part (TOML)
    own: dict[str, int] = field(default_factory=dict)  # bone -> pixels of the drawn part (TOML)
    parents: dict[str, str] = field(default_factory=dict)  # bone -> parent in the rig ('' for the root)
    outside: dict[str, tuple[int, int]] = field(default_factory=dict)  # bone with a detail that did not fit


def frames_of(r: RenderedAnimation) -> list[Frame]:
    folder = r.character.file.parent.parent

    def size(part: Part) -> int:
        mat = part_materials(part, r.project, r.character.colors).mat
        return int((fill_holes(mat)[0] > 0).sum())

    base = {bone: size(part) for bone, part in r.character.parts.items()}
    alternatives: dict[str, int] = {}
    for state in r.states:
        for name in state.swaps.values():
            if name not in alternatives:
                alternatives[name] = size(load_part(folder / "parts" / f"{name}.toml", r.project))
    return [
        Frame(
            rgba=render.rgba,
            mat=render.mat,
            tones=render.tones,
            masks=assembly.masks,
            anchors=assembly.anchors,
            angles={b: t.angle for b, t in assembly.transforms.items()},
            swapped=frozenset(state.swaps),
            base=base,
            own={**base, **{b: alternatives[n] for b, n in state.swaps.items()}},
            parents={name: bone.parent for name, bone in r.character.rig.bones.items()},
            outside=assembly.details_outside,
        )
        for render, assembly, state in zip(r.frames, r.assemblies, r.states)
    ]


def owners(frame: Frame) -> np.ndarray:
    """For each pixel, the bone that shows there ('' where there is no part)."""
    names = np.full(frame.mat.shape, "", dtype=object)
    for bone, mask in frame.masks.items():
        names[mask] = bone
    return names


def part_at(frame: Frame, x: int, y: int) -> str:
    """The part at the pixel; on the outline, a neighbour's. ``figure`` if there is none."""
    names = owners(frame)
    height, width = names.shape
    for dx, dy in ((0, 0), (0, -1), (-1, 0), (1, 0), (0, 1)):
        if 0 <= x + dx < width and 0 <= y + dy < height and names[y + dy, x + dx]:
            return names[y + dy, x + dx]
    return "figure"


def _pixels(mask: np.ndarray) -> list[tuple[int, int]]:
    return [(int(x), int(y)) for y, x in zip(*np.nonzero(mask))]


def allowed_colors(project: Project) -> set[tuple[int, int, int]]:
    """The project's ramps, plus the outline colors."""
    colors = {tuple(c) for ramp in project.palette.values() for c in ramp}
    if project.outline == "black":
        colors.add((0, 0, 0))
    elif project.outline == "selective":
        colors |= {_darken(ramp[TONE_SHADOW]) for ramp in project.palette.values()}
    return colors


def check_palette(frames: list[Frame], allowed: set) -> list[Problem]:
    problems = []
    for i, f in enumerate(frames):
        for x, y in _pixels(f.rgba[:, :, 3] > 0):
            color = tuple(int(v) for v in f.rgba[y, x, :3])
            if color not in allowed:
                problems.append(
                    Problem(
                        "palette", "error", i, part_at(f, x, y), (x, y),
                        f"color #{color[0]:02x}{color[1]:02x}{color[2]:02x} is not in the project palette",
                    )
                )
    return problems


def check_detail(frames: list[Frame]) -> list[Problem]:
    """Eye or buckle on the border of a part with no inner pixel to receive it."""
    return [
        Problem(
            "detail", "error", i, bone, pixel,
            "detail outside the silhouette: the part has no inner pixel to hold the detail, "
            "expected a pixel with all 4 neighbours filled",
        )
        for i, f in enumerate(frames)
        for bone, pixel in f.outside.items()
    ]


MAX_VARIATION = 0.10  # fraction of pixels more or fewer
MAX_VARIATION_ROTATED = 0.20  # majority downscaling changes the size of small parts


def check_size(frames: list[Frame]) -> list[Problem]:
    """Each frame, on its own, against the size of the part in the TOML.

    A swapped part is compared with the character's and is only a warning (it may be on purpose).
    A bone that only gets a part through ``swap`` is compared with the swapped part's own TOML.
    """
    problems = []
    for i, f in enumerate(frames):
        for bone, mask in f.masks.items():
            swapped = bone in f.swapped and bone in f.base
            expected = f.base[bone] if swapped else f.own[bone]
            rotated = abs(f.angles.get(bone, 0.0)) >= ROTATION_THRESHOLD
            limit = MAX_VARIATION_ROTATED if rotated else MAX_VARIATION
            size = int(mask.sum())
            if not size or abs(size - expected) <= limit * expected:
                continue
            problems.append(
                Problem(
                    "size", "warning" if swapped else "error", i, bone, _pixels(mask)[0],
                    f"the part has {size} pixels on the frame, expected {expected} as in the TOML "
                    f"(may vary at most {limit:.0%})" + (" [swapped part]" if swapped else ""),
                )
            )
    return problems


MAX_HEIGHT_JUMP = 1  # pixels between neighbouring frames
ORPHANS_PER_FRAME = 2


def _first_pixel(frame: Frame) -> tuple[int, int]:
    """The topmost pixel of the figure."""
    pixels = _pixels(frame.mat > 0)
    return pixels[0] if pixels else (0, 0)


def check_silhouette(frames: list[Frame], loop: bool) -> list[Problem]:
    """Height and area of the figure do not jump in a looping animation (idle, walk)."""
    if not loop:
        return []
    rows = [np.nonzero(f.mat.any(axis=1))[0] for f in frames]
    heights = [int(r[-1] - r[0] + 1) if len(r) else 0 for r in rows]
    areas = [int((f.mat > 0).sum()) for f in frames]
    median = float(np.median(areas))
    problems = []
    for i, f in enumerate(frames):
        x, y = _first_pixel(f)

        def warn(message: str) -> None:
            problems.append(Problem("silhouette", "warning", i, part_at(f, x, y), (x, y), message))

        jump = heights[i] - heights[i - 1]  # frame 0 is compared with the last one
        if abs(jump) > MAX_HEIGHT_JUMP:
            warn(f"the height jumps from {heights[i - 1]} to {heights[i]} pixels, expected at most {MAX_HEIGHT_JUMP}")
        if abs(areas[i] - median) > MAX_VARIATION * median:
            warn(f"the figure area is {areas[i]} pixels, expected {median:g} (may vary at most {MAX_VARIATION:.0%})")
    return problems


def detail_ids(project: Project) -> set[int]:
    ids = material_ids(project)
    return {ids[name] for name in project.details}


def check_orphans(frames: list[Frame], details: set[int]) -> list[Problem]:
    """Pixels with no neighbour (4 directions) of the same material. Details (eye) do not count."""
    problems = []
    for i, f in enumerate(frames):
        around = np.pad(f.mat, 1)
        same = np.zeros(f.mat.shape, dtype=bool)
        for neighbour in (around[:-2, 1:-1], around[2:, 1:-1], around[1:-1, :-2], around[1:-1, 2:]):
            same |= neighbour == f.mat
        loose = _pixels((f.mat > 0) & ~same & ~np.isin(f.mat, list(details)))
        if len(loose) <= ORPHANS_PER_FRAME:
            continue
        for x, y in loose:
            problems.append(
                Problem(
                    "orphans", "warning", i, part_at(f, x, y), (x, y),
                    f"isolated pixel ({len(loose)} on the frame, expected at most {ORPHANS_PER_FRAME})",
                )
            )
    return problems


def check_outline(frames: list[Frame]) -> list[Problem]:
    """Outline with no gaps (error) and no 2x2 outline blocks, the "doubled corner" (warning)."""
    problems = []
    for i, f in enumerate(frames):
        figure = f.mat > 0
        empty = np.pad(f.rgba[:, :, 3] == 0, 1, constant_values=True)
        exposed = figure & (empty[:-2, 1:-1] | empty[2:, 1:-1] | empty[1:-1, :-2] | empty[1:-1, 2:])
        for x, y in _pixels(exposed):
            problems.append(
                Problem("outline", "error", i, part_at(f, x, y), (x, y), "broken outline: the figure touches empty space")
            )
        line = (f.rgba[:, :, 3] > 0) & ~figure  # opaque without material = outline
        block = line[:-1, :-1] & line[1:, :-1] & line[:-1, 1:] & line[1:, 1:]
        for x, y in _pixels(block):
            problems.append(
                Problem("outline", "warning", i, part_at(f, x, y), (x, y), "outline with a doubled corner (2x2 block)")
            )
    return problems


ROTATION_SLACK = 2.0  # degrees: rounding of the interpolation is not a jump


def _step(a: Frame, b: Frame, bone: str) -> tuple[int, float]:
    """How far the part moved (pixels) and rotated (degrees) from one frame to another."""
    (ax, ay), (bx, by) = a.anchors[bone], b.anchors[bone]
    turn = (b.angles.get(bone, 0.0) - a.angles.get(bone, 0.0) + 180) % 360 - 180
    return max(abs(bx - ax), abs(by - ay)), abs(turn)


def _step_in_parent(a: Frame, b: Frame, bone: str, parent: str) -> tuple[float, float]:
    """Like ``_step``, but seen from inside the parent: what the child only inherits does not count."""

    def relative(f: Frame) -> tuple[float, float, float]:
        (x, y), (px, py) = f.anchors[bone], f.anchors[parent]
        turn = f.angles.get(parent, 0.0)
        rx, ry = rotate_vector(x - px, y - py, -turn)
        return rx, ry, f.angles.get(bone, 0.0) - turn

    (ax, ay, ag), (bx, by, bg) = relative(a), relative(b)
    return max(abs(bx - ax), abs(by - ay)), abs((bg - ag + 180) % 360 - 180)


def _only_inherits(frames: list[Frame], bone: str, jumping: set[str]) -> bool:
    """An ancestor jumps and, relative to its parent, this bone does not."""
    parents = frames[0].parents
    above = parents.get(bone, "")
    while above and above not in jumping:
        above = parents.get(above, "")
    parent = parents.get(bone, "")
    if not above or not all(parent in f.anchors for f in frames):
        return False
    inner = [_step_in_parent(a, b, bone, parent) for a, b in zip(frames, frames[1:])]
    moved, turned = _step_in_parent(frames[-1], frames[0], bone, parent)
    # with a rotated parent, rounding of the child's position may be worth up to 1 pixel
    slack = 1.0 if any(f.angles.get(parent, 0.0) for f in frames) else 0.0
    return moved <= max(p[0] for p in inner) + slack and turned <= max(p[1] for p in inner) + ROTATION_SLACK


def _jumping_parts(frames: list[Frame]) -> list[Problem]:
    last = len(frames) - 1
    problems = []
    for bone in frames[0].anchors:
        if not all(bone in f.anchors for f in frames):
            continue
        inner = [_step(a, b, bone) for a, b in zip(frames, frames[1:])]
        moved, turned = _step(frames[last], frames[0], bone)
        largest_move = max(p[0] for p in inner)
        largest_turn = max(p[1] for p in inner)
        if moved > largest_move:
            message = f"the loop jumps: the part moves {moved} px back to frame 0, its largest step is {largest_move}"
        elif turned > largest_turn + ROTATION_SLACK:
            message = f"the loop jumps: the part turns {turned:g} degrees on the way back, its largest step is {largest_turn:g}"
        else:
            continue
        problems.append(Problem("loop", "error", last, bone, frames[last].anchors[bone], message))
    jumping = {p.part for p in problems}
    return [p for p in problems if not _only_inherits(frames, p.part, jumping)]


def check_loop(frames: list[Frame], loop: bool) -> list[Problem]:
    """Going back to frame 0 cannot change more than a normal step, part by part and as a whole."""
    if not loop or len(frames) < 2:
        return []
    jumps = _jumping_parts(frames)
    if jumps:
        return jumps
    images = [f.rgba for f in frames]
    seam, largest = loop_jump(images)
    last = len(frames) - 1
    f = frames[last]
    if largest == 0 or 0 < seam <= largest:
        return []
    if seam == 0:
        x, y = _first_pixel(f)
        severity, message = "warning", "the last frame repeats the first: the seam stalls"
    else:
        x, y = _pixels((images[last] != images[0]).any(axis=2))[0]
        severity = "error"
        message = f"the loop jumps: {seam} pixels change back to frame 0, the largest inner step is {largest}"
    part = part_at(f, x, y)
    if part == "figure":
        part = part_at(frames[0], x, y)
    return [Problem("loop", severity, last, part, (x, y), message)]


def check_bounds(frames: list[Frame]) -> list[Problem]:
    """No figure pixel on the frame border (that is where the outline goes)."""
    problems = []
    for i, f in enumerate(frames):
        border = np.ones(f.mat.shape, dtype=bool)
        border[1:-1, 1:-1] = False
        for x, y in _pixels(border & (f.mat > 0)):
            problems.append(
                Problem("bounds", "error", i, part_at(f, x, y), (x, y), "figure cut off: pixel on the frame border")
            )
    return problems


def _part_values(frame: Frame, names: np.ndarray, bone: str) -> dict:
    """Visible part pixel, in part coordinates -> ((material, tone), position in the frame)."""
    if bone not in frame.anchors:
        return {}
    ax, ay = frame.anchors[bone]
    return {
        (x - ax, y - ay): ((int(frame.mat[y, x]), int(frame.tones[y, x])), (x, y))
        for x, y in _pixels(names == bone)
    }


def _runs(sequence: list, circular: bool) -> list[list]:
    """[value, frame, position, length] of each run where the pixel value does not change."""
    runs: list[list] = []
    for number, (value, position) in sequence:
        if runs and runs[-1][0] == value:
            runs[-1][3] += 1
        else:
            runs.append([value, number, position, 1])
    if circular and len(runs) > 1 and runs[0][0] == runs[-1][0]:
        runs[0][3] += runs.pop()[3]  # the seam is a single run
    return runs


def _returning(runs: list[list], circular: bool) -> list[int]:
    """Indices of the runs that change the pixel and then go back to the previous value."""
    total = len(runs)
    if circular and total == 2:  # two values taking turns: the shorter one flickers
        return [0 if runs[0][3] < runs[1][3] else 1]
    if total < 3:
        return []
    indices = range(total) if circular else range(1, total - 1)
    return [i for i in indices if runs[i - 1][0] == runs[(i + 1) % total][0]]


def _explained(owner_maps: list, values: list, pixel, numbers: list[int], number: int) -> bool:
    """Some part entered or left the pixel's 3x3 neighbourhood when it changed or when it went back."""

    def neighbourhood(i: int) -> list:
        x, y = values[i][pixel][1]
        return np.pad(owner_maps[i], 1, constant_values="")[y : y + 3, x : x + 3].tolist()

    value, total = values[number][pixel][0], len(numbers)

    def boundary(step: int) -> tuple[int, int]:
        """(last frame with the run's value, first with another), walking in that direction."""
        current = numbers.index(number)
        for _ in range(total):
            following = (current + step) % total
            if values[numbers[following]][pixel][0] != value:
                return numbers[current], numbers[following]
            current = following
        return number, number

    return any(neighbourhood(inside) != neighbourhood(outside) for inside, outside in (boundary(-1), boundary(1)))


def check_flicker(frames: list[Frame], loop: bool) -> list[Problem]:
    """A part pixel that changes tone or material and goes back.

    The pixel is compared in part coordinates, so the offset does not count, and neither does
    what the other parts do. Applies while the part is straight (rotation below 10 degrees,
    which does not change the drawing); when rotated, only frames with the same angle are compared.
    """
    owner_maps = [owners(f) for f in frames]
    bones = dict.fromkeys(b for f in frames for b in f.masks)
    tone_names = ("shadow", "base", "light")
    problems = []
    for bone in bones:
        groups: dict = {}
        for i, f in enumerate(frames):
            angle = f.angles.get(bone, 0.0)
            groups.setdefault(None if abs(angle) < ROTATION_THRESHOLD else angle, []).append(i)
        values = [_part_values(f, owner_maps[i], bone) for i, f in enumerate(frames)]
        for numbers in groups.values():
            for pixel in sorted({p for i in numbers for p in values[i]}):
                runs = _runs([(i, values[i][pixel]) for i in numbers if pixel in values[i]], loop)
                pixel_frames = [i for i in numbers if pixel in values[i]]
                for k in _returning(runs, loop):
                    (material, tone), number, position, _ = runs[k]
                    material_before, tone_before = runs[k - 1][0]
                    if _explained(owner_maps, values, pixel, pixel_frames, number):
                        continue
                    if material != material_before:
                        message = "the pixel's material changes and goes back"
                    else:
                        message = f"the tone goes from {tone_names[tone_before]} to {tone_names[tone]} and back"
                    problems.append(Problem("flicker", "warning", number, bone, position, message))
    return sorted(problems, key=lambda p: (p.frame, p.part, p.pixel))


# proportions between the views of a character
_GROUPS = (("head", "head"), ("torso", "torso"), ("legs", "leg"))


def _heights(character: Character) -> dict[str, tuple[int, str, int]]:
    """group -> (height in pixels in the rest pose, its tallest bone, top y)."""
    origins = forward_kinematics(character.rig)
    heights = {}
    for group, prefix in _GROUPS:
        extremes = {}
        for bone, part in character.parts.items():
            if not (bone == prefix or (group == "legs" and bone.startswith(prefix))):
                continue
            filled = [y for y, row in enumerate(part.grid) if row.strip(".")]
            if filled:
                top = origins[bone].origin[1] - part.pivot[1]
                extremes[bone] = (top + filled[0], top + filled[-1])
        if extremes:
            highest = min(a for a, _ in extremes.values())
            lowest = max(b for _, b in extremes.values())
            tallest = max(extremes, key=lambda b: extremes[b][1] - extremes[b][0])
            heights[group] = (lowest - highest + 1, tallest, highest)
    return heights


def check_proportions(folder: Path, project: Project, name: str) -> tuple[list[Problem], str | None]:
    """Head, torso and legs with the same height as in the ``view_of`` character.

    Returns the warnings and, if there was nothing to compare, the reason.
    """
    character = load_character(folder, name, project)
    if character.view_of is None:
        return [], "character without view_of"
    reference = load_character(folder, character.view_of, project)
    here, there = _heights(character), _heights(reference)
    common = [g for g, _ in _GROUPS if g in here and g in there]
    if not common:
        return [], "no head, torso or leg* bones in both views"
    origins = forward_kinematics(character.rig)
    width = project.base_size[0]
    problems = []
    for group in common:
        (height, bone, top), expected = here[group], there[group][0]
        if height == expected:
            continue
        x = origins[bone].origin[0]
        if character.mirrored:
            x = width - 1 - x
        problems.append(
            Problem(
                "proportions", "warning", 0, bone, (x, top),
                f"the height of {group} is {height} pixels, in view '{character.view_of}' it is {expected}, "
                "expected the same",
                character=name,
            )
        )
    return problems, None


# --------------------------------------------------------------------------
# runner (CLI and MCP)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Report:
    problems: list[Problem]  # what was not accepted
    accepted: list[Problem]
    leftovers: list[str]  # lint.toml entries that matched nothing
    animations: list[tuple[str, str]]  # (character, animation) checked
    errors: list[str] = field(default_factory=list)  # files that prevented checking
    skipped: list[str] = field(default_factory=list)  # animations of another rig
    # (check, reason) -> "character/animation" where it did not run
    not_run: dict[tuple[str, str], list[str]] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return bool(self.errors) or any(p.severity == "error" for p in self.problems)


def check_sheet(sheet: Path, frames: list[Frame], allowed: set) -> list[Problem]:
    """The exported spritesheet against the render: reports once if it differs."""
    regenerate = "regenerate it with pixelrig anim"

    def one(severity: str, message: str, frame: int = 0, pixel=(0, 0), part="figure") -> list[Problem]:
        return [Problem("sheet", severity, frame, part, pixel, f"{sheet.as_posix()}: {message}")]

    try:
        with Image.open(sheet) as image:
            rgba = np.array(image.convert("RGBA"))
    except (OSError, ValueError, SyntaxError):
        return one("error", f"not a readable PNG, {regenerate}")
    height, width = frames[0].mat.shape
    if rgba.shape[0] != height or rgba.shape[1] % width:
        return one(
            "warning",
            f"out of date: the image is {rgba.shape[1]}x{rgba.shape[0]}, expected frames of "
            f"{width}x{height}; {regenerate}",
        )
    drawn = [rgba[:, i : i + width] for i in range(0, rgba.shape[1], width)]
    for i, frame_image in enumerate(drawn):
        f = frames[min(i, len(frames) - 1)]
        outside = check_palette([replace(f, rgba=frame_image)], allowed)
        if outside:
            p = outside[0]
            return one("error", f"{p.message} (edited or out of date sheet: {regenerate})", i, p.pixel, p.part)
    if len(drawn) != len(frames):
        return one("warning", f"out of date: it has {len(drawn)} frames, the animation has {len(frames)}; {regenerate}")
    for i, (frame_image, f) in enumerate(zip(drawn, frames)):
        different = _pixels((frame_image != f.rgba).any(axis=2))
        if different:
            x, y = different[0]
            return one(
                "warning", f"out of date: {len(different)} pixels differ from the render; {regenerate}",
                i, (x, y), part_at(f, x, y),
            )
    return []


def check_animation(
    folder: Path, project: Project, character: str, animation: str
) -> tuple[list[Problem], dict[str, str]]:
    """Problems of one combination and, for each check that did not run, the reason."""
    try:
        r = render_animation(folder, character, animation)
    except DoesNotFitError as error:  # without frames, the other checks have nothing to look at
        problems = [Problem("bounds", "error", error.frame, error.bone, error.pixel, error.problems[0])]
        not_run = {c: "the figure does not fit in the frame" for c in CHECKS if c != "bounds"}
    else:
        frames = frames_of(r)
        loop = r.animation.loop
        allowed = allowed_colors(project)
        not_run = {}
        problems = check_palette(frames, allowed)
        problems += check_size(frames) + check_detail(frames)
        problems += check_orphans(frames, detail_ids(project))
        if len(frames) >= (2 if loop else 3):  # with fewer there is no way to change and go back
            problems += check_flicker(frames, loop)
        else:
            not_run["flicker"] = "too few frames to compare"
        if loop and len(frames) > 1:
            problems += check_silhouette(frames, loop)
        else:
            not_run["silhouette"] = "animation without loop or with a single frame"
        if loop and len(frames) > 1:
            problems += check_loop(frames, loop)
        else:
            not_run["loop"] = "animation without loop or with a single frame"
        if project.outline != "none":
            problems += check_outline(frames) + check_bounds(frames)
        else:  # without outline the figure may touch the border; assembly refuses what leaves the frame
            not_run["outline"] = not_run["bounds"] = "project without outline"
        sheet = folder / "output" / f"{character}_{animation}.png"
        if sheet.is_file():
            problems += check_sheet(sheet, frames, allowed)
        else:
            not_run["sheet"] = "no spritesheet in output/"
    return [replace(p, character=character, animation=animation) for p in problems], not_run


def _matches(accept: Accept, p: Problem) -> bool:
    return p.severity == "warning" and all(
        expected is None or expected == found
        for expected, found in (
            (accept.check, p.check),
            (accept.character, p.character),
            (accept.animation, p.animation),
            (accept.frame, p.frame),
            (accept.part, p.part),
            (accept.pixel, p.pixel),
        )
    )


def _split(found: list[Problem], accepts: list[Accept], problems: list, accepted: list) -> set[int]:
    """Sends each finding to ``problems`` or ``accepted``; returns the lines of the entries used."""
    used: set[int] = set()
    for problem in found:
        matched = [accept for accept in accepts if _matches(accept, problem)]
        used.update(x.line for x in matched)
        (accepted if matched else problems).append(problem)
    return used


def all_names(folder: Path, subfolder: str) -> list[str]:
    names = sorted(a.stem for a in (folder / subfolder).glob("*.toml"))
    if not names:
        raise FormatError([f"{(folder / subfolder).as_posix()}: no .toml file to check"])
    return names


def is_other_rig(folder: Path, project: Project, character: str, animation: str) -> bool:
    """The animation does not fit this character's rig, but fits another one."""

    def fits(rig) -> bool:
        try:
            load_animation(folder, animation, rig)
        except FormatError:
            return False
        return True

    def rig_of(name: str):
        try:
            return load_character(folder, name, project).rig
        except FormatError:
            return None  # the problem is the character's, not the combination's

    rig = rig_of(character)
    if rig is None:
        return False
    try:
        load_animation(folder, animation, rig)
        return False
    except OtherRigError as error:  # the animation itself says which rig it is for
        if (folder / "rigs" / f"{error.rig}.toml").is_file():
            return True
    except FormatError:
        pass
    others = (rig_of(name) for name in all_names(folder, "characters"))
    return any(o is not None and o.name != rig.name and fits(o) for o in others)


def check(project_dir: str | Path, character: str | None = None, animation: str | None = None) -> Report:
    """Runs the linter on the requested characters and animations (default: all) and applies lint.toml.

    A combination with an invalid file goes into ``errors`` and does not stop the others.
    """
    folder = Path(project_dir)
    project = load_project(folder / "project.toml")
    accepts = load_lint(folder, CHECKS)
    characters = [character] if character else all_names(folder, "characters")
    animations = [animation] if animation else all_names(folder, "anims")
    requested = character is not None and animation is not None

    problems, accepted, used, checked, errors, skipped = [], [], set(), [], [], []
    not_run_all: dict[tuple[str, str], list[str]] = {}
    ran: set[tuple[str, str, str]] = set()  # (character, animation, check)
    for c in characters:
        since = len(checked)
        for a in animations:
            if not requested and is_other_rig(folder, project, c, a):
                skipped.append(f"skipped: {c}/{a}: animation of another rig")
                ran.update((c, a, name) for name in CHECKS)
                continue
            try:
                found, not_run = check_animation(folder, project, c, a)
            except FormatError as error:
                errors += [m for m in error.problems if m not in errors]
                for name in CHECKS:
                    not_run_all.setdefault((name, "file with errors"), []).append(f"{c}/{a}")
                continue
            checked.append((c, a))
            ran.update((c, a, name) for name in CHECKS if name not in not_run)
            for name, reason in not_run.items():
                not_run_all.setdefault((name, reason), []).append(f"{c}/{a}")
            used |= _split(found, accepts, problems, accepted)
        if len(checked) == since:
            continue
        try:  # once per character, not per animation
            found, reason = check_proportions(folder, project, c)
        except FormatError as error:
            errors += [m for m in error.problems if m not in errors]
            continue
        if reason:
            not_run_all.setdefault(("proportions", reason), []).append(c)
        used |= _split(found, accepts, problems, accepted)

    # an entry is only "left over" if everything it could match was actually checked
    existing = [
        (c, a)
        for c in sorted(x.stem for x in (folder / "characters").glob("*.toml"))
        for a in sorted(x.stem for x in (folder / "anims").glob("*.toml"))
    ]
    leftovers = [
        f"lint.toml:{x.line}: the '{x.check}' entry matched no warning"
        for x in accepts
        if x.line not in used
        and all(
            (c, a, x.check) in ran
            for c, a in existing
            if x.character in (None, c) and x.animation in (None, a)
        )
    ]
    return Report(problems, accepted, leftovers, checked, errors, skipped, not_run_all)


def format_problem(problem: Problem) -> str:
    x, y = problem.pixel
    where = "/".join(n for n in (problem.character, problem.animation) if n)
    return (
        f"{problem.severity} [{problem.check}] {where} "
        f"frame {problem.frame}, part {problem.part}, ({x}, {y}): {problem.message}"
    )


def report_text(report: Report) -> str:
    """The whole report, as ``check`` and the MCP server show it."""
    return "\n".join([*map(format_problem, report.problems), *summary(report)])


# --------------------------------------------------------------------------
# a single render (part or pose): the checks one frame allows
# --------------------------------------------------------------------------

_NEED_ANIMATION = ("silhouette", "loop", "flicker", "sheet")


def _check_frame(
    folder: Path, frame: Frame, project: Project, character: str, where: str, excluded: dict[str, str],
    proportions: list[Problem] = (),
) -> Report:
    """Runs on the frame everything not in ``excluded`` (check -> reason) and applies lint.toml."""
    checks = {
        "palette": lambda: check_palette([frame], allowed_colors(project)),
        "size": lambda: check_size([frame]),
        "orphans": lambda: check_orphans([frame], detail_ids(project)),
        "outline": lambda: check_outline([frame]),
        "bounds": lambda: check_bounds([frame]),
        "proportions": lambda: proportions,
        "detail": lambda: check_detail([frame]),
    }
    excluded = {**{c: "needs an animation" for c in _NEED_ANIMATION}, **excluded}
    found = [
        replace(p, character=character)
        for name, run in checks.items()
        if name not in excluded
        for p in run()
    ]
    problems: list[Problem] = []
    accepted: list[Problem] = []
    _split(found, load_lint(folder, CHECKS), problems, accepted)
    not_run: dict[tuple[str, str], list[str]] = {}
    for name in CHECKS:
        if name in excluded:
            not_run[name, excluded[name]] = [where]
    return Report(problems, accepted, [], [(character, where)], not_run=not_run)


def check_part(project_dir: str | Path, name: str) -> Report:
    """Linter for a single part."""
    folder = Path(project_dir)
    project = load_project(folder / "project.toml")
    part = load_part(folder / "parts" / f"{name}.toml", project)
    render = render_part(part, project)
    raw = part_materials(part, project).mat
    details = detail_ids(project)
    stuck = (inner_details(raw, details) & ~interior(raw)).any()
    frame = Frame(
        render.rgba, render.mat, render.tones, {name: render.mat > 0}, {name: part.pivot}, {},
        outside={name: part.pivot} if stuck else {},
    )
    excluded = dict.fromkeys(("size", "bounds", "proportions"), "a part on its own is not assembled into a character")
    if project.outline == "none":
        excluded["outline"] = "project without outline"
    return _check_frame(folder, frame, project, "", name, excluded)


def check_pose(
    project_dir: str | Path, character: str, pose: str = "idle", bones: dict | None = None
) -> Report:
    """Linter for a character assembled in a pose."""
    folder = Path(project_dir)
    project, assembled, _, assembly, render = render_pose(folder, character, pose, bones)

    def size(part: Part) -> int:
        mat = part_materials(part, project, assembled.colors).mat
        return int((fill_holes(mat)[0] > 0).sum())

    base = {bone: size(part) for bone, part in assembled.parts.items()}
    frame = Frame(
        render.rgba, render.mat, render.tones, assembly.masks, assembly.anchors,
        {b: t.angle for b, t in assembly.transforms.items()}, base=base, own=base,
        outside=assembly.details_outside,
    )
    excluded = {}
    if project.outline == "none":
        excluded = dict.fromkeys(("outline", "bounds"), "project without outline")
    proportions, reason = check_proportions(folder, project, character)
    if reason:
        excluded["proportions"] = reason
    return _check_frame(folder, frame, project, character, f"{character}/{pose}", excluded, proportions)


def summary(report: Report) -> list[str]:
    """Closing lines: what passed, what failed, what did not run and the count."""
    failing = {p.check for p in report.problems}
    missing = {name for name, _ in report.not_run}
    passed = [c for c in CHECKS if report.animations and c not in failing | missing]
    errors = sum(p.severity == "error" for p in report.problems) + len(report.errors)
    warnings = sum(p.severity == "warning" for p in report.problems)
    lines = [f"error: {m}" for m in report.errors] + report.leftovers + report.skipped
    lines.append("passed: " + (", ".join(passed) or "none"))
    if failing:
        lines.append("failed: " + ", ".join(c for c in CHECKS if c in failing))
    groups: dict[tuple, list[str]] = {}  # same reason and same animations: one line
    for (name, reason), where in report.not_run.items():
        groups.setdefault((reason, tuple(where)), []).append(name)
    for (reason, where), names in groups.items():
        lines.append(f"did not run: {', '.join(names)} ({reason}: {', '.join(where)})")
    lines.append(f"{errors} errors, {warnings} warnings, {len(report.accepted)} accepted by lint.toml")
    return lines


# --------------------------------------------------------------------------
# approved reference and review sheet
# --------------------------------------------------------------------------


def approve(project_dir: str | Path, character: str, animation: str) -> list[Path]:
    """Writes the current frames to ``reference/``: the standard ``review`` compares against."""
    folder = Path(project_dir)
    r = render_animation(folder, character, animation)
    base = folder / "reference" / f"{character}_{animation}"
    height, width = r.frames[0].rgba.shape[:2]
    data = {
        "frame_size": [width, height],
        "frames": len(r.frames),
        "fps": r.animation.fps,
        "loop": r.animation.loop,
    }
    return [
        save_spritesheet([f.rgba for f in r.frames], base.with_suffix(".png")),
        save_json(data, base.with_suffix(".json")),
    ]


def _read_reference(png: Path, width: int, height: int, redo: str) -> np.ndarray:
    """The approved sheet, checked against its .json and the project's current size."""
    data_file = png.with_suffix(".json")
    try:
        data = json.loads(data_file.read_text(encoding="utf-8"))
        old = [int(v) for v in data["frame_size"]]
        count = int(data["frames"])
    except (OSError, ValueError, KeyError, TypeError):
        raise FormatError(
            [f"{data_file.as_posix()}: could not read frame_size and frames, expected the JSON from: {redo}"]
        ) from None
    if old != [width, height]:
        raise FormatError(
            [
                f"{data_file.as_posix()}: the reference has {'x'.join(map(str, old))} frames and the current "
                f"render is {width}x{height}; approve again with {redo}"
            ]
        )
    try:
        with Image.open(png) as image:
            rgba = np.array(image.convert("RGBA"))
    except (OSError, ValueError, SyntaxError):
        raise FormatError([f"{png.as_posix()}: not a readable PNG; approve again with {redo}"]) from None
    if rgba.shape[:2] != (height, width * count):
        raise FormatError(
            [f"{png.as_posix()}: the image does not match the .json ({count} frames); approve again with {redo}"]
        )
    return rgba


@dataclass(frozen=True)
class Review:
    image: Path
    text_file: Path
    text: str  # ASCII of each frame and the list of problems


def review(project_dir: str | Path, character: str, animation: str) -> Review:
    """Review sheet in ``output/``: reference and new result side by side, ASCII and problems."""
    folder = Path(project_dir)
    reference = folder / "reference" / f"{character}_{animation}.png"
    if not reference.is_file():
        raise FormatError(
            [
                f"{reference.as_posix()}: there is no approved reference, expected to run first "
                f"pixelrig approve {character} {animation}"
            ]
        )
    r = render_animation(folder, character, animation)
    height, width = r.frames[0].rgba.shape[:2]
    rgba = _read_reference(reference, width, height, f"pixelrig approve {character} {animation}")
    old = [rgba[:, i : i + width] for i in range(0, rgba.shape[1], width)]

    report = check(folder, character, animation)
    lines = [frames_ascii(r.frames)]
    lines.append("problems:")
    lines += [format_problem(p) for p in report.problems] or ["none"]
    lines += summary(report)
    text = "\n".join(lines) + "\n"

    base = folder / "output" / f"{character}_{animation}_review"
    image = save_review(old, [f.rgba for f in r.frames], base.with_suffix(".png"), r.project.preview_scale)
    base.with_suffix(".txt").write_text(text, encoding="utf-8")
    return Review(image, base.with_suffix(".txt"), text)
