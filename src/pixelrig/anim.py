"""Keyframe animation: interpolation, hold, swap and export.

An animation is a list of keys in ``anims/<name>.toml``. Each key may have:

* ``bones``: angle in degrees per bone (added to the base pose);
* ``pos``: offset in pixels per bone (added to the rig position; the bone and everything
  attached to it move together);
* ``z``: changes the z of a bone;
* ``swap``: changes the part drawn on a bone;
* ``hold``: how many extra frames the key's values stay still;
* ``pose``: the key's base pose; ``interpolation``: mode of the segment starting at it.

Rules:

* Angles and offsets are interpolated between the active key and the next one (``linear``,
  ``smooth`` = smoothstep, ``step`` = stays at the key's value) and **always rounded**: offset
  to a whole pixel, angle to a whole degree (half rounds away from zero, so +0.5 and -0.5
  behave the same).
* ``loop = true``: after the last key the interpolation goes back to the first one, as if it
  were at frame ``frames``. Without loop, the last value stays still.
* ``z`` and ``swap`` do not interpolate: they apply from a key up to the frame before the next
  key (held frames included) and go back to the rig default on keys that do not declare them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from pixelrig.export import (
    save_gif,
    save_json,
    save_spritesheet,
    save_strip,
)
from pixelrig.loader import (
    Animation,
    Character,
    FormatError,
    Key,
    Part,
    Project,
    load_animation,
    load_character,
    load_part,
    load_pose,
    load_project,
)
from pixelrig.render import Render, finalize, to_ascii
from pixelrig.rig import Assembly, DoesNotFitError, assemble_character


def round_symmetric(value: float) -> int:
    """Nearest whole pixel; half goes away from zero (0.5 -> 1 and -0.5 -> -1)."""
    return int(math.copysign(math.floor(abs(value) + 0.5), value))


def ease(t: float, mode: str) -> float:
    """Fraction of the way covered at ``t`` (0 to 1) in the interpolation mode."""
    if mode == "step":
        return 0.0
    if mode == "smooth":
        return t * t * (3 - 2 * t)
    return t


@dataclass(frozen=True)
class FrameState:
    """Everything that changes in the character on a frame, already rounded."""

    angles: dict[str, float]  # whole degrees, base pose included
    offsets: dict[str, tuple[int, int]]
    z: dict[str, int]
    swaps: dict[str, str]  # bone -> part name
    line: int = 1  # line of the key in effect on this frame, for error messages


def _expand_holds(keys: tuple[Key, ...]) -> list[Key]:
    """Each key with ``hold = N`` becomes itself and a copy N frames later."""
    out: list[Key] = []
    for k in keys:
        out.append(k)
        if k.hold:
            out.append(replace(k, frame=k.frame + k.hold, hold=0))
    return out


def animation_states(animation: Animation, folder: str | Path, rig) -> list[FrameState]:
    """The state of each frame of the animation, interpolated and rounded."""
    folder = Path(folder)
    poses: dict[str, dict[str, float]] = {}

    def base(name: str) -> dict[str, float]:
        if name not in poses:
            poses[name] = load_pose(folder, name, rig)
        return poses[name]

    keys = _expand_holds(animation.keys)
    used_bones = sorted(
        {b for k in keys for b in (*k.bones, *k.pos)} | {b for k in keys for b in base(k.pose or animation.pose)}
    )

    def values(k: Key) -> tuple[dict[str, float], dict[str, tuple[float, float]]]:
        pose = base(k.pose or animation.pose)
        angles = {b: pose.get(b, 0.0) + k.bones.get(b, 0.0) for b in used_bones}
        offsets = {b: tuple(map(float, k.pos.get(b, (0, 0)))) for b in used_bones}
        return angles, offsets

    states: list[FrameState] = []
    for f in range(animation.frames):
        index = max(i for i, k in enumerate(keys) if k.frame <= f)
        active = keys[index]
        if index + 1 < len(keys):
            following, following_frame = keys[index + 1], keys[index + 1].frame
        elif animation.loop:
            following, following_frame = keys[0], keys[0].frame + animation.frames
        else:
            following, following_frame = active, active.frame + 1
        t = (f - active.frame) / (following_frame - active.frame)
        fraction = ease(t, active.interpolation or animation.interpolation)

        a0, d0 = values(active)
        a1, d1 = values(following)
        angles = {b: round_symmetric(a0[b] + (a1[b] - a0[b]) * fraction) for b in used_bones}
        offsets = {
            b: (
                round_symmetric(d0[b][0] + (d1[b][0] - d0[b][0]) * fraction),
                round_symmetric(d0[b][1] + (d1[b][1] - d0[b][1]) * fraction),
            )
            for b in used_bones
        }
        states.append(
            FrameState(
                angles={b: float(g) for b, g in angles.items() if g},
                offsets={b: d for b, d in offsets.items() if d != (0, 0)},
                z=dict(active.z),
                swaps=dict(active.swap),
                line=active.line,
            )
        )
    return states


@dataclass(frozen=True)
class RenderedAnimation:
    animation: Animation
    project: Project
    character: Character
    states: list[FrameState]
    frames: list[Render]
    assemblies: list[Assembly]


def render_animation(folder: str | Path, character_name: str, animation_name: str) -> RenderedAnimation:
    """Assembles and finalizes every frame. Each frame is built from scratch, the same way."""
    folder = Path(folder)
    project = load_project(folder / "project.toml")
    character = load_character(folder, character_name, project)
    animation = load_animation(folder, animation_name, character.rig)
    states = animation_states(animation, folder, character.rig)

    parts: dict[str, Part] = {}
    frames: list[Render] = []
    assemblies: list[Assembly] = []
    for number, state in enumerate(states):
        for bone, part_name in state.swaps.items():
            if part_name not in parts:
                parts[part_name] = load_part(folder / "parts" / f"{part_name}.toml", project)
        try:
            assembly = assemble_character(
                character,
                project,
                pose=state.angles,
                offsets=state.offsets,
                z=state.z,
                parts={bone: parts[name] for bone, name in state.swaps.items()},
            )
        except FormatError as error:
            where = f"{animation.file.as_posix()}:{state.line}: frame {number}"
            messages = [f"{where}: {p}" for p in error.problems]
            if isinstance(error, DoesNotFitError):
                raise DoesNotFitError(messages, error.bone, error.pixel, number) from None
            raise FormatError(messages) from None
        assemblies.append(assembly)
        frames.append(finalize(assembly.materials, project))
    return RenderedAnimation(animation, project, character, states, frames, assemblies)


def pixel_difference(a: np.ndarray, b: np.ndarray) -> int:
    """How many pixels differ between two RGBA frames."""
    return int((a != b).any(axis=2).sum())


def loop_jump(frames: list[np.ndarray]) -> tuple[int, int]:
    """(difference from the last to the first frame, largest difference between neighbouring frames).

    A loop closes well when the first number does not exceed the second (and is not zero, which
    would be a repeated frame at the seam).
    """
    inner = [pixel_difference(a, b) for a, b in zip(frames, frames[1:])]
    return pixel_difference(frames[-1], frames[0]), max(inner, default=0)


@dataclass(frozen=True)
class AnimationFiles:
    spritesheet: Path
    json: Path
    gif: Path
    strip: Path
    data: dict
    ascii: str  # every frame, one after the other


def frames_ascii(frames: list[Render]) -> str:
    return "\n".join(f"frame {i}\n{to_ascii(f)}\n" for i, f in enumerate(frames))


def sheet_data(r: RenderedAnimation, character: str, animation: str) -> dict:
    """The .json that goes with the spritesheet."""
    height, width = r.frames[0].rgba.shape[:2]
    return {
        "character": character,
        "animation": animation,
        "spritesheet": f"{character}_{animation}.png",
        "frame_size": [width, height],
        "frames": len(r.frames),
        "columns": len(r.frames),
        "rows": 1,
        "fps": r.animation.fps,
        "loop": r.animation.loop,
    }


def generate_animation(
    project_dir: str | Path,
    character_name: str,
    animation_name: str,
    output: str | Path | None = None,
) -> AnimationFiles:
    """Renders the animation and writes, into ``output`` (default ``<project>/output``):

    ``<character>_<anim>.png`` (spritesheet), ``.json``, ``.gif`` (scaled) and ``_strip.png``.
    """
    folder = Path(project_dir)
    r = render_animation(folder, character_name, animation_name)
    destination = Path(output) if output else folder / "output"
    base = f"{character_name}_{animation_name}"
    scale = r.project.preview_scale
    rgba = [f.rgba for f in r.frames]
    data = sheet_data(r, character_name, animation_name)
    return AnimationFiles(
        spritesheet=save_spritesheet(rgba, destination / f"{base}.png"),
        json=save_json(data, destination / f"{base}.json"),
        gif=save_gif(rgba, destination / f"{base}.gif", r.animation.fps, scale, r.animation.loop),
        strip=save_strip(rgba, destination / f"{base}_strip.png", scale),
        data=data,
        ascii=frames_ascii(r.frames),
    )
