"""Skeleton, poses, part rotation and character assembly.

Flow: forward kinematics (final position and angle of each bone) -> each part becomes a raw
material matrix, is rotated and shaded by its own silhouette -> the parts are pasted onto the
canvas by ``z`` -> ``render.finalize`` applies the inner and outer outlines to the whole
character. The figure must fit in the frame.

Conventions:

* Angles in degrees, positive clockwise on screen (leans to the right).
* Positions always in whole pixels. Kinematics rounds each bone's position once, from the
  parent's (integer) origin and the parent's final angle.
* RotSprite-style rotation, on the material matrix, without interpolating color: each
  destination pixel is measured with 8x8 subsamples, each subsample reads the source pixel by
  nearest neighbour (the same as upscaling the part 8x, rotating without interpolation and
  downscaling), and the pixel gets the most frequent material of the block (on a tie with
  transparent, the material wins).
* Materials with ``detail = true`` (eye, buckle) stay out of that majority: the part's body is
  rotated without them and each detail pixel is rotated as a point (rounded center) and
  stamped on top. That way a 1-pixel eye never disappears.
* A bone with ``inherits_rotation = false`` (the head) follows the parent's position but not its
  angle.
* Below 10 degrees the part is not rotated: it only shifts up to 1 pixel, in the direction the
  rotation would move its center. Children follow the real angle.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from pixelrig.export import save_png, save_preview
from pixelrig.loader import (
    Character,
    FormatError,
    Part,
    Project,
    Rig,
    load_character,
    load_pose,
    load_project,
    part_line,
)
from pixelrig.render import (
    NO_PART,
    Materials,
    Render,
    _without_details,
    canonical_letters,
    finalize,
    inner_details,
    interior,
    material_ids,
    part_materials,
    shade,
    to_ascii,
)

FACTOR = 8  # subsamples per pixel on each axis
ROTATION_THRESHOLD = 10.0  # degrees: below this, shift instead of rotating

Pose = dict[str, float]


# --------------------------------------------------------------------------
# forward kinematics
# --------------------------------------------------------------------------


def round_half_up(value: float) -> int:
    """Rounds to the nearest whole pixel (half goes up)."""
    return int(math.floor(value + 0.5))


def rotate_vector(x: float, y: float, degrees: float) -> tuple[float, float]:
    """Rotates (x, y) clockwise on screen (y grows downwards)."""
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    return x * c - y * s, x * s + y * c


@dataclass(frozen=True)
class Transform:
    origin: tuple[int, int]  # frame pixel where the bone's pivot is
    angle: float  # degrees: the parent's (if the bone inherits rotation) plus the bone's own


def _check_bones(rig: Rig, names, where: str) -> None:
    unknown = [b for b in names if b not in rig.bones]
    if unknown:
        raise FormatError(
            [
                f"{where}: bone '{unknown[0]}' is not in the rig '{rig.name}', "
                "expected one of: " + ", ".join(rig.bones)
            ]
        )


def forward_kinematics(
    rig: Rig,
    pose: Pose | None = None,
    offsets: dict[str, tuple[int, int]] | None = None,
) -> dict[str, Transform]:
    """Final position and angle of each bone, adding up the parents.

    A bone with ``inherits_rotation = false`` (the head) follows the neck's position, but its
    angle is only the pose's; its children inherit that angle, not the torso's.

    ``offsets`` adds whole pixels to a bone's position (relative to the parent, or absolute for
    the root); the bone and everything attached to it move together.
    """
    pose = pose or {}
    offsets = offsets or {}
    _check_bones(rig, pose, "pose")
    _check_bones(rig, offsets, "offset")
    result: dict[str, Transform] = {}
    for name in rig.order:
        bone = rig.bones[name]
        local = float(pose.get(name, 0.0))
        mx, my = offsets.get(name, (0, 0))
        position = (bone.position[0] + mx, bone.position[1] + my)
        if not bone.parent:
            result[name] = Transform(origin=position, angle=local)
            continue
        parent = result[bone.parent]
        # the position always follows the parent's angle; the bone's angle only inherits it if inherits_rotation
        dx, dy = rotate_vector(position[0], position[1], parent.angle)
        origin = (parent.origin[0] + round_half_up(dx), parent.origin[1] + round_half_up(dy))
        inherited = parent.angle if bone.inherits_rotation else 0.0
        result[name] = Transform(origin=origin, angle=inherited + local)
    return result


def effective_z(rig: Rig, z: dict[str, int] | None = None) -> dict[str, int]:
    """The z of each bone: the rig's, replaced by the animation's on that frame."""
    z = z or {}
    _check_bones(rig, z, "z")
    return {name: z.get(name, bone.z) for name, bone in rig.bones.items()}


def draw_order(rig: Rig, z: dict[str, int] | None = None) -> list[str]:
    """Bones from back to front: increasing z, and file order on ties."""
    names = list(rig.bones)
    effective = effective_z(rig, z)
    return sorted(names, key=lambda n: (effective[n], names.index(n)))


# --------------------------------------------------------------------------
# rotation of material matrices
# --------------------------------------------------------------------------


def _stamp_details(
    out: np.ndarray,
    mat: np.ndarray,
    details: frozenset[int] | set[int],
    pivot: tuple[int, int],
    half: int,
    degrees: float,
) -> None:
    """Rotates the center of each detail pixel as a point and stamps the pixel that contains it.

    If two details land on the same pixel, the second goes to the free neighbour closest to the
    exact point, so the number of detail pixels never changes.
    """
    taken: set[tuple[int, int]] = set()
    side = out.shape[0]
    must_be_inside = inner_details(mat, details)  # classified on the unrotated part
    inside = [(int(x), int(y)) for y, x in zip(*np.nonzero(interior(out)))]
    for y, x in zip(*np.nonzero(np.isin(mat, list(details)))):
        rx, ry = rotate_vector(x - pivot[0], y - pivot[1], degrees)
        fx, fy = half + 0.5 + rx, half + 0.5 + ry  # exact point in the destination, in pixels
        cx, cy = math.floor(fx), math.floor(fy)
        if (cx, cy) in taken:
            candidates = [
                (cx + dx, cy + dy)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                if (cx + dx, cy + dy) not in taken and 0 <= cx + dx < side and 0 <= cy + dy < side
            ]
            cx, cy = min(candidates, key=lambda c: (c[0] + 0.5 - fx) ** 2 + (c[1] + 0.5 - fy) ** 2)
        if must_be_inside[y, x] and (cx, cy) not in inside:  # landed on the border or outside: move in
            free = [c for c in inside if c not in taken]
            if free:
                cx, cy = min(free, key=lambda c: (c[0] + 0.5 - fx) ** 2 + (c[1] + 0.5 - fy) ** 2)
        taken.add((cx, cy))
        out[cy, cx] = mat[y, x]


def rotate_materials(
    mat: np.ndarray,
    pivot: tuple[int, int],
    degrees: float,
    details: frozenset[int] | set[int] = frozenset(),
) -> tuple[np.ndarray, tuple[int, int]]:
    """Rotates the matrix around the center of the ``pivot`` pixel, without interpolating.

    Returns the new matrix (square, pivot at the center) and the pivot position in it. No new
    value appears: only ids already in the matrix.

    The ids in ``details`` (eye, buckle) stay out of the majority downscale: the part's body is
    rotated without them (each detail replaced by the surrounding material) and then each
    detail pixel is rotated as a point and stamped on top.
    """
    if degrees % 360 == 0:
        return mat.copy(), pivot
    original = mat
    details = {d for d in details if (mat == d).any()}
    if details:
        mat = _without_details(mat, details)
    height, width = mat.shape
    px, py = pivot
    radius = max(
        math.hypot(cx - (px + 0.5), cy - (py + 0.5))
        for cx, cy in ((0, 0), (width, 0), (0, height), (width, height))
    )
    half = math.ceil(radius) + 1
    side = 2 * half + 1
    n = side * FACTOR

    # center of each subsample, in pixels, relative to the center of the pivot pixel
    offset = (np.arange(n) + 0.5) / FACTOR - (half + 0.5)
    dx, dy = np.meshgrid(offset, offset)
    a = math.radians(degrees)
    c, s = math.cos(a), math.sin(a)
    # inverse rotation: where, in the original part, each destination subsample comes from
    source_x = np.floor(dx * c + dy * s + (px + 0.5)).astype(int)
    source_y = np.floor(-dx * s + dy * c + (py + 0.5)).astype(int)
    inside = (source_x >= 0) & (source_x < width) & (source_y >= 0) & (source_y < height)
    samples = np.zeros((n, n), dtype=np.int16)
    samples[inside] = mat[source_y[inside], source_x[inside]]

    # downscale: most frequent material in each FACTOR x FACTOR block
    blocks = (
        samples.reshape(side, FACTOR, side, FACTOR)
        .transpose(0, 2, 1, 3)
        .reshape(side, side, FACTOR * FACTOR)
    )
    k = int(mat.max()) + 1
    counts = np.stack([(blocks == v).sum(axis=2) for v in range(k)], axis=2).astype(float)
    counts[:, :, 0] -= 0.5  # tie with transparent: the material wins
    out = counts.argmax(axis=2).astype(np.int16)
    if details:
        _stamp_details(out, original, details, pivot, half, degrees)
    return out, (half, half)


def small_offset(mat: np.ndarray, pivot: tuple[int, int], degrees: float) -> tuple[int, int]:
    """How far (at most 1 pixel per axis) the part's center would move if it rotated."""
    ys, xs = np.nonzero(mat)
    if len(xs) == 0 or degrees == 0:
        return (0, 0)
    cx = float(xs.mean()) - pivot[0]
    cy = float(ys.mean()) - pivot[1]
    rx, ry = rotate_vector(cx, cy, degrees)
    return (
        max(-1, min(1, round_half_up(rx - cx))),
        max(-1, min(1, round_half_up(ry - cy))),
    )


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Assembly:
    materials: Materials  # the whole character in the frame: ids, tones per part and z
    masks: dict[str, np.ndarray]  # bone -> pixels of its part in the frame (bool)
    transforms: dict[str, Transform]
    anchors: dict[str, tuple[int, int]]  # bone -> where the part's pivot ended up in the frame
    # bone -> its pivot, when the part has a detail on the border and no inner pixel to put it in
    details_outside: dict[str, tuple[int, int]] = field(default_factory=dict)


class DoesNotFitError(FormatError):
    """The figure does not fit in the frame; keeps where, for the linter to point at."""

    def __init__(self, problems: list[str], bone: str, pixel: tuple[int, int], frame: int = 0):
        super().__init__(problems)
        self.bone, self.pixel, self.frame = bone, pixel, frame


def _check_fits(
    character: Character,
    project: Project,
    bone: str,
    part: Part,
    gx: np.ndarray,
    gy: np.ndarray,
) -> None:
    """Error if any pixel of the part falls outside the frame or where the outline goes."""
    width, height = project.base_size
    m = 0 if project.outline == "none" else 1
    outside = (gx < m) | (gx >= width - m) | (gy < m) | (gy >= height - m)
    if not outside.any():
        return
    i = int(np.argmax(outside))
    free = " (1 free pixel on each side for the outline)" if m else ""
    raise DoesNotFitError(
        [
            f"{character.file.as_posix()}:{part_line(character, bone)}: part "
            f"'{part.name}' of bone '{bone}' does not fit in the {width}x{height} frame: pixel "
            f"({int(gx[i])}, {int(gy[i])}), expected x from {m} to {width - 1 - m} and "
            f"y from {m} to {height - 1 - m}{free}"
        ],
        bone,
        (int(gx[i]), int(gy[i])),
    )


_NEIGHBOURS = ((0, -1), (-1, 0), (1, 0), (0, 1))


def _has_pair(mat: np.ndarray) -> np.ndarray:
    """Pixels with some neighbour (4 directions) of the same material."""
    around = np.pad(mat, 1)
    pair = np.zeros(mat.shape, dtype=bool)
    for neighbour in (around[:-2, 1:-1], around[2:, 1:-1], around[1:-1, :-2], around[1:-1, 2:]):
        pair |= neighbour == mat
    return pair & (mat > 0)


def _clean_leftovers(
    canvas: np.ndarray, tones: np.ndarray, owners: np.ndarray, had_pair: np.ndarray, details: set[int],
    mirrored: bool,
) -> None:
    """A pixel left alone only because its equals were covered takes the material of a neighbour.

    The most frequent neighbour wins, preferably from the same part; on a tie, the lowest id.
    What was already alone in its own part, and every detail, stays as drawn.
    """
    height, width = canvas.shape
    # for a mirror, right to left: the source character's order, so the drawing comes out the same
    for y, x in sorted(zip(*np.nonzero(had_pair)), key=lambda p: (p[0], -p[1] if mirrored else p[1])):
        if int(canvas[y, x]) in details:
            continue
        neighbours = [
            (y + dy, x + dx)
            for dx, dy in _NEIGHBOURS
            if 0 <= y + dy < height and 0 <= x + dx < width and canvas[y + dy, x + dx]
        ]
        if not neighbours or any(canvas[v] == canvas[y, x] for v in neighbours):
            continue
        common = [v for v in neighbours if int(canvas[v]) not in details]
        candidates = [v for v in common if owners[v] == owners[y, x]] or common
        if candidates:
            how_many = Counter(int(canvas[v]) for v in candidates)
            chosen = min(candidates, key=lambda v: (-how_many[int(canvas[v])], int(canvas[v])))
            canvas[y, x], tones[y, x] = canvas[chosen], tones[chosen]


def assemble_character(
    character: Character,
    project: Project,
    pose: Pose | None = None,
    offsets: dict[str, tuple[int, int]] | None = None,
    z: dict[str, int] | None = None,
    parts: dict[str, Part] | None = None,
) -> Assembly:
    """Shades each part on its own and assembles them all on the skeleton, by z. No outline.

    ``offsets``, ``z`` and ``parts`` are what an animation changes on a frame: pixels added to a
    bone's position, its z and the part drawn on it.
    """
    rig = character.rig
    transforms = forward_kinematics(rig, pose, offsets)
    effective = effective_z(rig, z)
    frame_parts = dict(character.parts)
    if parts:
        _check_bones(rig, parts, "swap")
        frame_parts.update(parts)
    width, height = project.base_size
    canvas = np.zeros((height, width), dtype=np.int16)
    behind = np.zeros((height, width), dtype=bool)
    tones = np.zeros((height, width), dtype=np.int8)
    canvas_z = np.full((height, width), NO_PART, dtype=np.int16)
    masks: dict[str, np.ndarray] = {}
    owners = np.zeros((height, width), dtype=np.int16)
    had_pair = np.zeros((height, width), dtype=bool)  # had an equal neighbour in its own part
    anchors: dict[str, tuple[int, int]] = {}
    details_outside: dict[str, tuple[int, int]] = {}
    ids = material_ids(project)
    details = {ids[name] for name in project.details}

    for bone in draw_order(rig, z):
        part = frame_parts.get(bone)
        if part is None:
            continue
        of_part = part_materials(part, project, character.colors)
        raw, locked = of_part.mat, of_part.locked
        t = transforms[bone]
        if abs(t.angle) >= ROTATION_THRESHOLD:
            ready, pivot = rotate_materials(raw, part.pivot, t.angle, details)
            # the locked-tone mark rotates by the same rule, as a separate matrix
            mark, _ = rotate_materials(locked.astype(np.int16), part.pivot, t.angle)
            locked = mark > 0
            shift = (0, 0)
        else:
            ready, pivot = raw, part.pivot
            shift = small_offset(raw, part.pivot, t.angle)
        x0 = t.origin[0] - pivot[0] + shift[0]
        y0 = t.origin[1] - pivot[1] + shift[1]
        anchors[bone] = (x0 + pivot[0], y0 + pivot[1])
        if character.mirrored:  # flip the matrix before lighting, which keeps coming from the same side
            x0 = width - x0 - ready.shape[1]
            ready, locked = ready[:, ::-1], locked[:, ::-1]
            anchors[bone] = (width - 1 - anchors[bone][0], anchors[bone][1])
        if (inner_details(raw, details) & ~interior(raw)).any():
            details_outside[bone] = anchors[bone]
        ready, part_tones = shade(ready, project, locked)
        ys, xs = np.nonzero(ready)
        gx, gy = xs + x0, ys + y0
        _check_fits(character, project, bone, part, gx, gy)
        canvas[gy, gx] = ready[ys, xs]
        tones[gy, gx] = part_tones[ys, xs]
        behind[gy, gx] = effective[bone] < 0
        canvas_z[gy, gx] = effective[bone]
        masks[bone] = np.zeros(canvas.shape, dtype=bool)
        masks[bone][gy, gx] = True
        owners[gy, gx] = len(masks)
        had_pair[gy, gx] = _has_pair(ready)[ys, xs]

    _clean_leftovers(canvas, tones, owners, had_pair, details, character.mirrored)
    if character.mirrored:
        transforms = {
            bone: replace(t, origin=(width - 1 - t.origin[0], t.origin[1]), angle=-t.angle)
            for bone, t in transforms.items()
        }
    letter_of = canonical_letters(project)
    table = np.array(["."] + [letter_of[name] for name in ids], dtype="<U1")
    legend = {letter_of[name]: name for name in ids}
    return Assembly(
        materials=Materials(
            mat=canvas, letters=table[canvas], legend=legend, behind=behind, tones=tones, z=canvas_z
        ),
        masks=masks,
        transforms=transforms,
        anchors=anchors,
        details_outside=details_outside,
    )


# --------------------------------------------------------------------------
# interface shared by the CLI and the MCP server
# --------------------------------------------------------------------------


def parse_bones(items: list[str], rig: Rig | None = None) -> Pose:
    """Turns ``["torso=20", "arm_r=-30"]`` into ``{"torso": 20.0, "arm_r": -30.0}``."""
    pose: Pose = {}
    for item in items:
        bone, separator, value = item.partition("=")
        if not separator or not bone.strip():
            raise FormatError([f"--bone '{item}': expected bone=degrees, e.g. torso=20"])
        try:
            degrees = float(value)
        except ValueError:
            raise FormatError(
                [f"--bone '{item}': '{value}' is not a number, expected bone=degrees, e.g. torso=20"]
            ) from None
        bone = bone.strip()
        if rig is not None and bone not in rig.bones:
            raise FormatError(
                [f"--bone '{item}': bone '{bone}' is not in the rig '{rig.name}', expected one of: "
                 + ", ".join(rig.bones)]
            )
        pose[bone] = degrees
    return pose


@dataclass(frozen=True)
class CharacterFiles:
    png: Path
    png_scaled: Path
    ascii: str
    pose: Pose  # applied angles (pose file + --bone)


def render_pose(
    project_dir: str | Path, name: str, pose: str = "idle", bones: Pose | None = None
) -> tuple[Project, Character, Pose, Assembly, Render]:
    """The character assembled in a pose, in memory only (to save or to lint)."""
    folder = Path(project_dir)
    project = load_project(folder / "project.toml")
    character = load_character(folder, name, project)
    angles = load_pose(folder, pose, character.rig)
    angles.update(bones or {})
    assembly = assemble_character(character, project, angles)
    return project, character, angles, assembly, finalize(assembly.materials, project)


def generate_character(
    project_dir: str | Path,
    name: str,
    pose: str = "idle",
    bones: Pose | None = None,
) -> CharacterFiles:
    """Assembles ``characters/<name>.toml`` in ``poses/<pose>.toml`` and writes the PNGs to ``output/``.

    ``bones`` overrides pose angles, for example ``{"torso": 20}``.
    """
    folder = Path(project_dir)
    project, character, angles, assembly, render = render_pose(folder, name, pose, bones)

    suffix = "".join(f"_{bone}{degrees:g}" for bone, degrees in sorted((bones or {}).items()))
    base = f"{name}_{pose}{suffix}"
    scale = project.preview_scale
    output = folder / "output"
    return CharacterFiles(
        png=save_png(render.rgba, output / f"{base}.png"),
        png_scaled=save_preview(render.rgba, output / f"{base}_{scale}x.png", scale),
        ascii=to_ascii(render),
        pose=angles,
    )
