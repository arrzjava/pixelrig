"""PixelRig command line."""

import functools
from pathlib import Path

import typer

from pixelrig import __version__
from pixelrig.anim import generate_animation
from pixelrig.lint import approve, check, report_text, review
from pixelrig.loader import FormatError, error_messages
from pixelrig.project import create_variation, export, init_project, parse_colors, validate
from pixelrig.render import generate_part
from pixelrig.rig import generate_character, parse_bones


def _no_traceback(command):
    """Every error becomes a message with file and reason."""

    @functools.wraps(command)
    def protected(*args, **kwargs):
        try:
            return command(*args, **kwargs)
        except typer.Exit:
            raise
        except Exception as error:
            for message in error_messages(error):
                typer.echo(message, err=True)
            raise typer.Exit(1 if isinstance(error, (FormatError, OSError)) else 2)

    return protected


app = typer.Typer(
    name="pixelrig",
    help="A tool for AIs to create consistent pixel art and animations.",
    no_args_is_help=True,
)
render_app = typer.Typer(help="Renders parts, characters and poses.", no_args_is_help=True)
app.add_typer(render_app, name="render")

_PROJECT = typer.Option(Path("."), "--project", "-p", help="Project folder (where project.toml is).")


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"pixelrig {__version__}")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_show_version,
        is_eager=True,
        help="Shows the version and exits.",
    ),
) -> None:
    """PixelRig: the AI decides what, the code guarantees how."""


@render_app.command("part")
@_no_traceback
def render_part_cmd(
    name: str = typer.Argument(..., help="Part name, the file parts/<name>.toml."),
    project: Path = _PROJECT,
) -> None:
    """Draws a single part: real PNG, scaled PNG with grid and ASCII."""
    files = generate_part(project, name)
    typer.echo(files.ascii)
    typer.echo("")
    typer.echo(f"Real PNG:   {files.png.as_posix()}")
    typer.echo(f"Scaled PNG: {files.png_scaled.as_posix()}")


@render_app.command("character")
@_no_traceback
def render_character_cmd(
    name: str = typer.Argument(..., help="Character name, the file characters/<name>.toml."),
    pose: str = typer.Option("idle", "--pose", help="Base pose, the file poses/<pose>.toml."),
    bone: list[str] = typer.Option(
        [],
        "--bone",
        "-b",
        help="Angle in degrees of a bone, bone=degrees (clockwise is positive). Repeat the option "
        "for several bones. E.g. --bone torso=20 --bone arm_r=-30",
    ),
    project: Path = _PROJECT,
) -> None:
    """Assembles the character in a pose: real PNG, scaled PNG with grid and ASCII."""
    files = generate_character(project, name, pose=pose, bones=parse_bones(bone))
    typer.echo(files.ascii)
    typer.echo("")
    applied = ", ".join(f"{b}={g:g}" for b, g in files.pose.items() if g) or "none (all at 0)"
    typer.echo(f"Angles: {applied}")
    typer.echo(f"Real PNG:   {files.png.as_posix()}")
    typer.echo(f"Scaled PNG: {files.png_scaled.as_posix()}")


@app.command("anim")
@_no_traceback
def anim_cmd(
    character: str = typer.Argument(..., help="Character name, the file characters/<name>.toml."),
    animation: str = typer.Argument(..., help="Animation name, the file anims/<name>.toml."),
    project: Path = _PROJECT,
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Output folder (default: <project>/output)."
    ),
) -> None:
    """Generates the frames: spritesheet PNG, JSON, scaled GIF and the review strip."""
    files = generate_animation(project, character, animation, output)
    d = files.data
    typer.echo(
        f"{d['character']}/{d['animation']}: {d['frames']} frames of {d['frame_size'][0]}x"
        f"{d['frame_size'][1]}, {d['fps']:g} fps, {'loop' if d['loop'] else 'no loop'}"
    )
    for label, path in (
        ("Spritesheet", files.spritesheet),
        ("JSON", files.json),
        ("GIF", files.gif),
        ("Review strip", files.strip),
    ):
        typer.echo(f"{label + ':':14}{path.as_posix()}")


@app.command("check")
@_no_traceback
def check_cmd(
    character: str = typer.Argument(None, help="Character (default: all)."),
    animation: str = typer.Argument(None, help="Animation (default: all)."),
    project: Path = _PROJECT,
) -> None:
    """Runs the linter. Exits with code 1 if there is an error; a warning does not fail."""
    report = check(project, character, animation)
    typer.echo(report_text(report))
    if report.failed:
        raise typer.Exit(1)


@app.command("approve")
@_no_traceback
def approve_cmd(
    character: str = typer.Argument(..., help="Character."),
    animation: str = typer.Argument(..., help="Animation."),
    project: Path = _PROJECT,
) -> None:
    """Copies the current frames to reference/."""
    for file in approve(project, character, animation):
        typer.echo(f"Reference: {file.as_posix()}")


@app.command("review")
@_no_traceback
def review_cmd(
    character: str = typer.Argument(..., help="Character."),
    animation: str = typer.Argument(..., help="Animation."),
    project: Path = _PROJECT,
) -> None:
    """Reference and new result side by side, with the ASCII and the linter problems."""
    result = review(project, character, animation)
    typer.echo(result.text)
    typer.echo(f"Review sheet: {result.image.as_posix()}")
    typer.echo(f"Text:         {result.text_file.as_posix()}")


@app.command("init")
@_no_traceback
def init_cmd(folder: Path = typer.Argument(..., help="Folder of the new project.")) -> None:
    """Creates a project with a palette, humanoid rig, base character and two animations."""
    for file in init_project(folder):
        typer.echo(f"Created: {file.as_posix()}")


@app.command("validate")
@_no_traceback
def validate_cmd(project: Path = _PROJECT) -> None:
    """Checks every TOML of the project."""
    result = validate(project)
    for error in result.errors:
        typer.echo(error)
    typer.echo(f"{len(result.checked)} files checked, {len(result.errors)} errors")
    if result.errors:
        raise typer.Exit(1)


@app.command("vary")
@_no_traceback
def vary_cmd(
    character: str = typer.Argument(..., help="Source character."),
    colors: list[str] = typer.Option(..., "--colors", help="material=material, e.g. cloth=pants. Repeat the option."),
    name: str = typer.Option(..., "--name", help="Name of the new character."),
    project: Path = _PROJECT,
) -> None:
    """A new character identical to another, with swapped color ramps."""
    file = create_variation(project, character, parse_colors(colors), name)
    typer.echo(f"Character: {file.as_posix()}")


@app.command("export")
@_no_traceback
def export_cmd(
    destination: Path = typer.Option(..., "--dest", "-d", help="Game folder that receives the files."),
    character: str = typer.Argument(None, help="Character (default: all)."),
    animation: str = typer.Argument(None, help="Animation (default: all)."),
    target: str = typer.Option("love", "--target", help="Target engine. Only love for now."),
    project: Path = _PROJECT,
) -> None:
    """Writes the spritesheet PNG and JSON into the game folder."""
    for file in export(project, destination, character, animation, target):
        typer.echo(f"Exported: {file.as_posix()}")
