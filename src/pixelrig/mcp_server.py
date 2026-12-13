"""MCP server: the same functions as the CLI, as tools for an AI.

The tool docstrings are the manual the AI reads. Nothing here writes to stdout, which is the
protocol channel.
"""

from __future__ import annotations

import functools
from pathlib import Path

from mcp.server.fastmcp import FastMCP, Image
from mcp.server.fastmcp.exceptions import ToolError

from pixelrig import lint, project
from pixelrig.anim import generate_animation
from pixelrig.loader import error_messages
from pixelrig.render import generate_part
from pixelrig.rig import generate_character

GUIDE = Path(__file__).parent / "guide.md"

server = FastMCP(
    "pixelrig",
    instructions="Consistent pixel art and animations from TOML files. Call guide first.",
    log_level="WARNING",
)


def tool(function):
    """Registers the tool and turns every error into a message with file and reason."""

    @functools.wraps(function)
    def protected(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except Exception as error:
            raise ToolError("\n".join(error_messages(error))) from None

    # structured_output=False: the answer is text and image, with no output schema
    server.tool(structured_output=False)(protected)
    return protected


def _abs(path: str) -> Path:
    """Absolute path, so the answer does not depend on where the server is running."""
    return Path(path).expanduser().resolve()


def _paths(label: str, files) -> str:
    return "\n".join(f"{label}: {f.as_posix()}" for f in files)


@tool
def guide() -> str:
    """CALL THIS FIRST, once per conversation, before any other PixelRig tool.

    Takes nothing. Returns the format of every TOML file (project, part, rig, character, pose,
    animation, lint.toml), the engine rules and the work cycle.
    """
    return GUIDE.read_text(encoding="utf-8")


@tool
def init_project(folder: str) -> str:
    """Creates a new art project. Call guide first.

    When to use: the folder has no project.toml yet. Takes `folder` (created if missing; a
    relative path is resolved from the current folder). Writes a palette, humanoid rig, parts,
    the `base` character, the `idle` pose, the `idle` and `walk` animations and lint.toml. Never
    overwrites: if any of these files already exists, nothing is written. Returns the created files.
    """
    return _paths("Created", project.init_project(_abs(folder)))


@tool
def validate(folder: str) -> str:
    """Checks every TOML of the project. Call guide first.

    When to use: after writing or changing any file, before rendering. Takes the project
    `folder`. Returns one error per line, as "file:line: what happened, what was expected", and
    the count. Draws nothing.
    """
    result = project.validate(_abs(folder))
    total = f"{len(result.checked)} files checked, {len(result.errors)} errors"
    return "\n".join([*result.errors, total])


@tool
def render_part(folder: str, name: str) -> list:
    """Draws a single part. Call guide first.

    When to use: right after writing or changing parts/<name>.toml. Takes the project `folder`
    and the part `name` (without .toml). Returns the 8x image (look at it), the ASCII (material
    letter + tone: + light, = base, - shadow; ## outline), the files written to output/ and the
    linter. The preview gets a 1 pixel margin for the outline.
    """
    root = _abs(folder)
    files = generate_part(root, name)
    report = lint.report_text(lint.check_part(root, name))
    written = _paths("Written", [files.png, files.png_scaled])
    return [Image(path=files.png_scaled), f"{files.ascii}\n\n{report}\n\n{written}"]


@tool
def render_pose(folder: str, character: str, pose: str = "idle", bones: dict[str, float] | None = None) -> list:
    """Assembles the character in a pose. Call guide first.

    When to use: to check proportions, joints and draw order before animating. Takes the project
    `folder`, the `character`, the `pose` (a file in poses/) and, optionally, `bones` with angles
    in degrees that replace the pose's, e.g. {"torso": 20, "arm_r": -30} (positive is clockwise).
    Returns the 8x image (look at it), the ASCII, the angles used, the single-frame linter and the
    files written to output/.
    """
    root = _abs(folder)
    files = generate_character(root, character, pose=pose, bones=bones)
    report = lint.report_text(lint.check_pose(root, character, pose, bones))
    angles = ", ".join(f"{b}={g:g}" for b, g in files.pose.items() if g) or "all at 0"
    written = _paths("Written", [files.png, files.png_scaled])
    return [
        Image(path=files.png_scaled),
        f"{files.ascii}\n\nAngles: {angles}\n{report}\n\n{written}",
    ]


@tool
def render_animation(folder: str, character: str, animation: str) -> list:
    """Generates every frame of an animation. Call guide first.

    When to use: after validating with no errors. Takes the project `folder`, the `character`
    and the `animation` (a file in anims/). Returns the strip with all frames at 8x, numbered
    (look at it), the ASCII of each frame, the linter and the files written to output/
    (spritesheet PNG, JSON, GIF and strip).
    """
    root = _abs(folder)
    files = generate_animation(root, character, animation)
    report = lint.report_text(lint.check(root, character, animation))
    written = _paths("Written", [files.spritesheet, files.json, files.gif, files.strip])
    return [Image(path=files.strip), f"{files.ascii}\n{report}\n\n{written}"]


@tool
def check(folder: str, character: str | None = None, animation: str | None = None) -> str:
    """Runs the linter. Call guide first.

    When to use: after rendering and before saying you are done. Takes the project `folder` and,
    optionally, `character` and `animation` (without them, checks everything). Returns each
    problem with severity, check, frame, part (bone), pixel and reason, then what passed, failed
    and did not run. Fix errors; a warning is either fixed or accepted in lint.toml.
    """
    return lint.report_text(lint.check(_abs(folder), character, animation))


@tool
def review_sheet(folder: str, character: str, animation: str) -> list:
    """Compares the current animation with the approved one. Call guide first.

    When to use: after a change, if there already is a reference (approve tool). Takes the
    `folder`, the `character` and the `animation`. Returns an image with the reference on the left
    and the new result on the right, one frame per row (look at it), the ASCII and the linter
    problems. Do at most 3 rounds of fixes before showing the user.
    """
    result = lint.review(_abs(folder), character, animation)
    written = _paths("Written", [result.image, result.text_file])
    return [Image(path=result.image), f"{result.text}\n{written}"]


@tool
def approve(folder: str, character: str, animation: str) -> str:
    """Writes the current frames as the reference in reference/. Call guide first.

    When to use: ONLY when the user approves the result, because it replaces the previous
    reference and becomes the standard for review_sheet. Takes the `folder`, the `character` and
    the `animation`. Returns the written files.
    """
    return _paths("Reference", lint.approve(_abs(folder), character, animation))


@tool
def create_variation(folder: str, character: str, colors: dict[str, str], name: str) -> str:
    """Creates a character identical to another, with other colors. Call guide first.

    When to use: enemies, skins and uniforms. Takes the `folder`, the source `character`,
    `colors` as {part_material: new_material} (both in the [palette] of project.toml), e.g.
    {"cloth": "pants"}, and the `name` of the new character. Never overwrites. Returns the path
    of the created file.
    """
    return f"Character: {project.create_variation(_abs(folder), character, colors, name).as_posix()}"


@tool
def export(
    folder: str,
    destination: str,
    character: str | None = None,
    animation: str | None = None,
    target: str = "love",
) -> str:
    """Takes the animations to the game folder. Call guide first.

    When to use: when the result is ready. Takes the project `folder`, the `destination` (game
    folder; a relative path is resolved from the current folder), optional `character` and
    `animation` (without them, all) and the `target` (only "love" for now). Writes
    <character>_<animation>.png (frames side by side) and .json (frame size, frames, fps, loop),
    replacing files of the same name. Writes no game code. Returns the paths.
    """
    files = project.export(_abs(folder), _abs(destination), character, animation, target)
    return _paths("Exported", files)


def main() -> None:
    server.run()


if __name__ == "__main__":
    main()
