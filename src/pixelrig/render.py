"""Turns parts into pixels: shading, outline and palette colors.

The render has two separate stages. When a character is assembled, each part is shaded on its
own (``shade``, after rotating) and only then pasted into the frame; the inner and outer
outlines are applied to the assembled frame (``finalize``):

1. **Raw material matrix** (``Materials``): only material ids per pixel, no light, no outline,
   no color. ``part_materials`` builds one. Ids are global to the project (palette order,
   starting at 1; 0 is transparent), so matrices of different parts are comparable.
2. **Finalized render** (``Render``): ``finalize`` closes pockets of up to 3 pixels, applies the
   shading (if the matrix does not carry tones yet), the inner outline, the palette colors
   and the outer outline.

Rules (all computed here, never painted by hand):

* Closed pockets. Before anything else, a pocket of up to 3 empty pixels surrounded by the
  figure (not touching the grid border) is filled with the majority material of the pixels
  around it (tie: the lowest id). Emptiness that reaches the border, like the gap between the
  legs, stays empty.
* Part behind the body. Pixels of bones with negative z (``Materials.behind``) go down one tone
  (light->base->shadow) after orphan cleanup: depth without painting anything by hand.
* Light per part. The three rules below look only at the part's own silhouette: what a part
  shades or not never depends on where the others are.
* Locked tone. A lowercase letter in the legend is the same material, but the pixel is always in
  shadow: it gets no computed light (a neck that only shows when the head moves up).
* Inner outline. Where a pixel touches (4 neighbours) a part with lower z, it uses the shadow
  tone of its own material: the front part separates from the back one.
* Neighbour shading. Only an **empty** pixel counts as an edge (outside the grid or
  transparent); a neighbour of another material counts as filled. For each pixel the empty
  neighbours on the light side and on the opposite side are counted. More empty on the light
  side: light tone. More empty on the opposite side: shadow tone. Tie: base tone. Diagonal
  light uses the two orthogonal neighbours of each side (top and left for ``top-left``).
* Cast shadow. A material with ``casts_shadow = true`` darkens by one tone (light->base->shadow,
  never beyond shadow) the pixel of another material right below it, on the side opposite to
  the light. The axis is vertical when the light has a vertical component (diagonals included)
  and horizontal when it is ``left`` or ``right``.
* Orphan cleanup. After light and cast shadow, a light or shadow pixel with no neighbour (4
  directions) of the same material and tone goes back to base. A lone pixel of a different
  tone only looks like dirt.
* Outline: transparent pixels touching (4 neighbours) the figure. With ``selective`` the color
  is the darkened shadow tone of the neighbouring material (the darkest one, if there is more
  than one neighbour). The preview of a single part gets a 1 pixel margin on each side; the
  character frame has exactly ``base_size``, outline included.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pixelrig.export import save_png, save_preview
from pixelrig.loader import LIGHTS, Color, Part, Project, load_part, load_project

TONE_SHADOW, TONE_BASE, TONE_LIGHT = 0, 1, 2
SELECTIVE_FACTOR = (6, 10)  # darkens to 60%
BLACK: Color = (0, 0, 0)
OUTLINE_LETTER = "#"
EMPTY_LETTER = "."
TONE_MARK = {TONE_LIGHT: "+", TONE_BASE: "=", TONE_SHADOW: "-"}
NO_PART = np.iinfo(np.int16).max  # z of a pixel that belongs to no part


@dataclass(frozen=True)
class Materials:
    """Raw material matrix: no light, no outline, no color."""

    mat: np.ndarray  # (H, W) int16: 0 transparent, otherwise the global material id
    letters: np.ndarray  # (H, W) str: legend letter, '.' empty (only for the ASCII)
    legend: dict[str, str]  # letter -> material (only for the ASCII)
    # pixels coming from a bone with z < 0 (behind the body): one tone darker
    behind: np.ndarray | None = None
    # filled only in an assembled frame: the tone of each pixel, computed part by part, and the z
    # of the part that painted it (NO_PART where there is no part)
    tones: np.ndarray | None = None
    z: np.ndarray | None = None
    # pixels with a lowercase legend letter: tone locked in shadow
    locked: np.ndarray | None = None


@dataclass(frozen=True)
class Render:
    """Finalized image: light, cast shadow, colors and outline already applied."""

    rgba: np.ndarray  # (H, W, 4) uint8
    mat: np.ndarray  # (H, W) int16: final material ids (no outline), pockets already filled
    letters: np.ndarray  # (H, W) str: legend letter, '#' outline, '.' empty
    tones: np.ndarray  # (H, W) int8: 0 shadow, 1 base, 2 light (only where there is material)
    margin: int  # margin pixels on each side (0 or 1)
    legend: dict[str, str]


@dataclass(frozen=True)
class PartFiles:
    png: Path
    png_scaled: Path
    ascii: str


def material_ids(project: Project) -> dict[str, int]:
    """Global id of each material: its order in the palette, starting at 1."""
    return {name: i + 1 for i, name in enumerate(project.palette)}


def canonical_letters(project: Project) -> dict[str, str]:
    """One letter per material, the same in any part: the initial of the name, or the next free one.

    Used by the ASCII of an assembled character, where each part may use different letters.
    """
    used: set[str] = set()
    letters: dict[str, str] = {}
    for name in project.palette:
        candidates = [c.upper() for c in name if c.isalpha()] + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
        letter = next(c for c in candidates if c not in used)
        used.add(letter)
        letters[name] = letter
    return letters


def _without_details(mat: np.ndarray, details: frozenset[int] | set[int]) -> np.ndarray:
    """Replaces each detail pixel with the most common material around it (or empty)."""
    base = mat.copy()
    height, width = mat.shape
    for y, x in zip(*np.nonzero(np.isin(mat, list(details)))):
        around = [
            int(mat[yy, xx])
            for yy in range(max(0, y - 1), min(height, y + 2))
            for xx in range(max(0, x - 1), min(width, x + 2))
            if (yy, xx) != (y, x) and mat[yy, xx] > 0 and int(mat[yy, xx]) not in details
        ]
        base[y, x] = max(set(around), key=lambda v: (around.count(v), -v)) if around else 0
    return base


def interior(mat: np.ndarray) -> np.ndarray:
    """Filled pixels whose 4 neighbours are also filled: the inside of the silhouette."""
    filled = np.pad(mat > 0, 1)
    return filled[1:-1, 1:-1] & filled[:-2, 1:-1] & filled[2:, 1:-1] & filled[1:-1, :-2] & filled[1:-1, 2:]


def inner_details(mat: np.ndarray, details: frozenset[int] | set[int]) -> np.ndarray:
    """The detail pixels that must stay inside the silhouette (eye, buckle).

    A detail group touching emptiness on opposite sides (left and right, or top and bottom) is
    shape, like a blade or a ring, and may stay on the border.
    """
    is_detail = np.isin(mat, list(details)) & (mat > 0)
    seen = np.zeros(mat.shape, dtype=bool)
    height, width = mat.shape
    for start in zip(*np.nonzero(is_detail)):
        if seen[start]:
            continue
        group, queue, empties = [], [start], set()
        seen[start] = True
        while queue:
            y, x = queue.pop()
            group.append((y, x))
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                yy, xx = y + dy, x + dx
                if not (0 <= yy < height and 0 <= xx < width) or not mat[yy, xx]:
                    empties.add((dy, dx))
                elif is_detail[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    queue.append((yy, xx))
        if {(-1, 0), (1, 0)} <= empties or {(0, -1), (0, 1)} <= empties:
            for pixel in group:
                is_detail[pixel] = False
    return is_detail


def pull_details_inside(
    mat: np.ndarray, letters: np.ndarray, details: frozenset[int] | set[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Moves each detail on the border to the nearest inner pixel (horizontally first)."""
    stuck = inner_details(mat, details) & ~interior(mat)
    if not stuck.any():
        return mat, letters
    body = _without_details(mat, details)
    free = [p for p in zip(*np.nonzero(interior(mat))) if int(mat[p]) not in details]
    new, new_letters = mat.copy(), letters.copy()
    for y, x in zip(*np.nonzero(stuck)):
        if not free:
            break  # no inner pixel: it stays, and the linter reports it
        target = min(free, key=lambda p: (abs(p[0] - y) + abs(p[1] - x), abs(p[0] - y), p[0], p[1]))
        free.remove(target)
        new[target], new_letters[target] = mat[y, x], letters[y, x]
        new[y, x] = body[y, x]
        same = np.argwhere((mat == body[y, x]) & (mat > 0))
        new_letters[y, x] = letters[tuple(same[0])] if len(same) else EMPTY_LETTER
    return new, new_letters


def part_materials(part: Part, project: Project, colors: Mapping[str, str] | None = None) -> Materials:
    """Stage 1: converts the part grid into a matrix of material ids.

    ``colors`` swaps materials (e.g. ``{"cloth": "pants"}``) before turning them into ids.
    """
    ids = material_ids(project)
    colors = colors or {}
    width, height = part.size
    mat = np.zeros((height, width), dtype=np.int16)
    letters = np.full((height, width), EMPTY_LETTER, dtype="<U1")
    for y, row in enumerate(part.grid):
        for x, c in enumerate(row):
            if c != ".":
                material = part.legend[c]
                mat[y, x] = ids[colors.get(material, material)]
                letters[y, x] = c
    mat, letters = pull_details_inside(mat, letters, {ids[name] for name in project.details})
    return Materials(mat=mat, letters=letters, legend=dict(part.legend), locked=np.char.islower(letters))


def _neighbour(mat: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Value of the neighbour at (dx, dy) of each pixel; 0 outside the grid."""
    height, width = mat.shape
    pad = np.pad(mat, 1)
    return pad[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]


MAX_HOLE = 3  # closed pockets up to this size (in pixels) are filled


def fill_holes(mat: np.ndarray, maximum: int = MAX_HOLE) -> tuple[np.ndarray, np.ndarray]:
    """Fills an empty pocket surrounded by the figure, up to ``maximum`` pixels.

    Pocket = group of empty pixels (4 directions) that does not touch the grid border. Each
    pocket gets the majority material of the pixels around it (tie: the lowest id). Emptiness
    reaching the grid border, like the gap between the legs, stays empty, and so do pockets
    larger than ``maximum``. Returns the new matrix and the mask of the filled pixels.
    """
    height, width = mat.shape
    new = mat.copy()
    filled = np.zeros(mat.shape, dtype=bool)
    seen = np.zeros(mat.shape, dtype=bool)
    for y0 in range(height):
        for x0 in range(width):
            if mat[y0, x0] or seen[y0, x0]:
                continue
            group = [(x0, y0)]
            seen[y0, x0] = True
            around: set[tuple[int, int]] = set()
            touches_border = False
            i = 0
            while i < len(group):
                x, y = group[i]
                i += 1
                if x in (0, width - 1) or y in (0, height - 1):
                    touches_border = True
                for nx, ny in ((x, y - 1), (x - 1, y), (x + 1, y), (x, y + 1)):
                    if not (0 <= nx < width and 0 <= ny < height):
                        continue
                    if mat[ny, nx]:
                        around.add((nx, ny))
                    elif not seen[ny, nx]:
                        seen[ny, nx] = True
                        group.append((nx, ny))
            if touches_border or len(group) > maximum:
                continue
            ids = [int(mat[ny, nx]) for nx, ny in around]
            chosen = max(set(ids), key=lambda v: (ids.count(v), -v))
            for x, y in group:
                new[y, x] = chosen
                filled[y, x] = True
    return new, filled


def compute_tones(mat: np.ndarray, light: str) -> np.ndarray:
    """Tone (0 shadow, 1 base, 2 light) of each pixel, by the empty-neighbour rule."""
    dx, dy = LIGHTS[light]
    light_side = [(dx, 0)] * bool(dx) + [(0, dy)] * bool(dy)
    lit = np.zeros(mat.shape, dtype=np.int8)
    unlit = np.zeros(mat.shape, dtype=np.int8)
    for ox, oy in light_side:
        lit += _neighbour(mat, ox, oy) == 0
        unlit += _neighbour(mat, -ox, -oy) == 0
    tones = np.full(mat.shape, TONE_BASE, dtype=np.int8)
    tones[lit > unlit] = TONE_LIGHT
    tones[unlit > lit] = TONE_SHADOW
    return tones


def apply_cast_shadows(
    mat: np.ndarray, tones: np.ndarray, light: str, casting_ids: set[int] | frozenset[int]
) -> np.ndarray:
    """Darkens by one tone the pixel of another material right below a casting one."""
    dx, dy = LIGHTS[light]
    ox, oy = (0, dy) if dy else (dx, 0)  # neighbour on the light side, on the main axis
    near = _neighbour(mat, ox, oy)
    cast = np.isin(near, list(casting_ids)) & (near != mat) & (mat > 0)
    new = tones.copy()
    new[cast] = np.maximum(tones[cast] - 1, TONE_SHADOW)
    return new


def clean_orphans(mat: np.ndarray, tones: np.ndarray) -> np.ndarray:
    """A light or shadow pixel with no neighbour (4 directions) of the same material and tone goes back to base.

    The decision uses the tones from before the cleanup (a single pass, no cascading).
    """
    paired = np.zeros(mat.shape, dtype=bool)
    for dx, dy in ((0, -1), (-1, 0), (1, 0), (0, 1)):
        paired |= (_neighbour(mat, dx, dy) == mat) & (_neighbour(tones, dx, dy) == tones)
    orphan = (mat > 0) & (tones != TONE_BASE) & ~paired
    new = tones.copy()
    new[orphan] = TONE_BASE
    return new


def _silhouette_tones(mat: np.ndarray, project: Project) -> np.ndarray:
    """Light, cast shadow and orphan cleanup looking only at the given matrix."""
    ids = material_ids(project)
    tones = compute_tones(mat, project.light)
    tones = apply_cast_shadows(mat, tones, project.light, {ids[name] for name in project.casting})
    return clean_orphans(mat, tones)


def shade(
    mat: np.ndarray, project: Project, locked: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Shades a part on its own: returns the matrix with pockets filled and the tones.

    Pixels in ``locked`` stay in shadow, whatever the light.
    """
    closed, _ = fill_holes(mat)
    tones = _silhouette_tones(closed, project)
    if locked is not None:
        tones[locked & (closed > 0)] = TONE_SHADOW
    return closed, tones


def inner_edges(mat: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Pixels touching (4 neighbours) a part with lower z than theirs."""
    around = np.pad(z, 1, constant_values=NO_PART)
    height, width = z.shape
    edge = np.zeros(z.shape, dtype=bool)
    for dx, dy in ((0, -1), (-1, 0), (1, 0), (0, 1)):
        edge |= around[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width] < z
    return edge & (mat > 0) & (z != NO_PART)


def _darken(color: Color) -> Color:
    num, den = SELECTIVE_FACTOR
    return (color[0] * num // den, color[1] * num // den, color[2] * num // den)


def finalize(materials: Materials, project: Project) -> Render:
    """Stage 2: tones (if not ready yet), inner outline, colors and outline."""
    ids = material_ids(project)
    name_of = {i: name for name, i in ids.items()}

    mat, filled = fill_holes(materials.mat)
    letters = materials.letters.copy()
    for y, x in zip(*np.nonzero(filled)):  # the new pixel takes the letter of a neighbour of the same material
        for dx, dy in ((0, -1), (-1, 0), (1, 0), (0, 1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < mat.shape[0] and 0 <= xx < mat.shape[1] and mat[yy, xx] == mat[y, x] and not filled[yy, xx]:
                letters[y, x] = letters[yy, xx]
                break
    if materials.tones is None:
        tones = _silhouette_tones(mat, project)
        if materials.locked is not None:
            tones[materials.locked & (mat > 0)] = TONE_SHADOW
    else:
        tones = np.where(filled, TONE_BASE, materials.tones).astype(np.int8)
    if materials.behind is not None:
        darken = materials.behind & (mat > 0)
        tones = np.where(darken, np.maximum(tones - 1, TONE_SHADOW), tones).astype(np.int8)

    if materials.z is not None:
        tones = np.where(inner_edges(mat, materials.z), TONE_SHADOW, tones).astype(np.int8)

    # only the preview of a single part grows; the assembled frame already has the base size
    margin = 1 if materials.z is None and project.outline != "none" else 0
    if margin:
        mat = np.pad(mat, margin)
        tones = np.pad(tones, margin, constant_values=TONE_BASE)
        letters = np.pad(letters, margin, constant_values=EMPTY_LETTER)

    height, width = mat.shape
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            if mat[y, x]:
                color = project.palette[name_of[int(mat[y, x])]][int(tones[y, x])]
                rgba[y, x] = (*color, 255)

    if project.outline != "none":
        for y in range(height):
            for x in range(width):
                if mat[y, x]:
                    continue
                neighbours = [
                    (x + dx, y + dy)
                    for dx, dy in ((0, -1), (-1, 0), (1, 0), (0, 1))
                    if 0 <= x + dx < width and 0 <= y + dy < height and mat[y + dy, x + dx]
                ]
                if not neighbours:
                    continue
                if project.outline == "black":
                    color = BLACK
                else:  # selective
                    color = min(
                        (
                            _darken(project.palette[name_of[int(mat[vy, vx])]][TONE_SHADOW])
                            for vx, vy in neighbours
                        ),
                        key=sum,
                    )
                rgba[y, x] = (*color, 255)
                letters[y, x] = OUTLINE_LETTER

    return Render(
        rgba=rgba,
        mat=mat,
        letters=letters,
        tones=tones,
        margin=margin,
        legend=dict(materials.legend),
    )


def render_part(part: Part, project: Project) -> Render:
    """Shortcut: the part's raw matrix followed by ``finalize``."""
    return finalize(part_materials(part, project), project)


def to_ascii(render: Render) -> str:
    """One 2-character cell per pixel: letter + tone (+ light, = base, - shadow).

    ``##`` is outline and ``..`` is transparent.
    """
    rows = []
    for y in range(render.letters.shape[0]):
        cells = []
        for x in range(render.letters.shape[1]):
            letter = str(render.letters[y, x])
            if letter == EMPTY_LETTER:
                cells.append("..")
            elif letter == OUTLINE_LETTER:
                cells.append("##")
            else:
                cells.append(letter + TONE_MARK[int(render.tones[y, x])])
        rows.append(" ".join(cells))
    legend = ", ".join(f"{c}={m}" for c, m in render.legend.items())
    rows.append(f"legend: {legend}; ## outline, .. empty; + light, = base, - shadow")
    return "\n".join(rows)


def generate_part(project_dir: str | Path, name: str) -> PartFiles:
    """Renders ``parts/<name>.toml`` and writes ``output/<name>.png`` and ``<name>_<N>x.png``."""
    folder = Path(project_dir)
    project = load_project(folder / "project.toml")
    part = load_part(folder / "parts" / f"{name}.toml", project)
    render = render_part(part, project)
    output = folder / "output"
    scale = project.preview_scale
    return PartFiles(
        png=save_png(render.rgba, output / f"{name}.png"),
        png_scaled=save_preview(render.rgba, output / f"{name}_{scale}x.png", scale),
        ascii=to_ascii(render),
    )
