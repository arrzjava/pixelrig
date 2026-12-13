"""MCP server, called by an in-memory MCP client."""

import base64
import io
import re
import tomllib
from pathlib import Path

import anyio
import pytest
from conftest import ROOT, replace_in_file
from mcp.shared.memory import create_connected_server_and_client_session
from PIL import Image

from pixelrig.lint import CHECKS
from pixelrig.mcp_server import server

TOOLS = {
    "guide",
    "init_project",
    "validate",
    "render_part",
    "render_pose",
    "render_animation",
    "check",
    "review_sheet",
    "approve",
    "create_variation",
    "export",
}


def converse(*calls):
    """One session: each call is (tool, arguments); returns the results."""

    async def session():
        async with create_connected_server_and_client_session(server) as client:
            return [await client.call_tool(name, arguments) for name, arguments in calls]

    return anyio.run(session)


def call(tool, /, **arguments):
    return converse((tool, arguments))[0]


def text(result) -> str:
    return "\n".join(c.text for c in result.content if c.type == "text")


def images(result) -> list[Image.Image]:
    return [Image.open(io.BytesIO(base64.b64decode(c.data))) for c in result.content if c.type == "image"]


@pytest.fixture
def game(tmp_path):
    folder = tmp_path / "game"
    assert not call("init_project", folder=str(folder)).isError
    return folder


def list_tools():
    async def session():
        async with create_connected_server_and_client_session(server) as client:
            return (await client.list_tools()).tools

    return anyio.run(session)


def test_exposes_the_tools_with_a_manual():
    tools = {t.name: t for t in list_tools()}
    assert set(tools) == TOOLS
    for name, tool in tools.items():
        assert len(tool.description) > 100, name
        if name != "guide":
            assert "guide" in tool.description, f"{name} does not say to call guide first"
            assert "folder" in tool.inputSchema["required"], name


def test_guide_explains_the_format_and_the_cycle():
    guide = text(call("guide"))
    for excerpt in [*TOOLS - {"guide"}, *CHECKS, "lint.toml", "inherits_rotation", "swap", "hold"]:
        assert excerpt in guide, excerpt
    blocks = re.findall(r"```toml\n(.*?)```", guide, re.S)
    assert len(blocks) >= 6
    for block in blocks:
        tomllib.loads(block)


def test_full_cycle(game, tmp_path):
    folder = str(game)
    validation, part, pose, anim, checking, no_ref, approved, sheet, variation, exported = converse(
        ("validate", {"folder": folder}),
        ("render_part", {"folder": folder, "name": "head"}),
        ("render_pose", {"folder": folder, "character": "base", "bones": {"torso": 20}}),
        ("render_animation", {"folder": folder, "character": "base", "animation": "walk"}),
        ("check", {"folder": folder}),
        ("review_sheet", {"folder": folder, "character": "base", "animation": "walk"}),
        ("approve", {"folder": folder, "character": "base", "animation": "walk"}),
        ("review_sheet", {"folder": folder, "character": "base", "animation": "walk"}),
        ("create_variation", {"folder": folder, "character": "base", "colors": {"cloth": "pants"}, "name": "enemy"}),
        ("export", {"folder": folder, "destination": str(tmp_path / "dest")}),
    )
    for result in (validation, part, pose, anim, checking, approved, sheet, variation, exported):
        assert not result.isError, text(result)

    assert "0 errors" in text(validation)

    assert images(part)[0].size == (96, 96)  # 12x12 head at 8x
    assert "legend:" in text(part) and "0 errors, 0 warnings" in text(part)
    assert (game / "output" / "head_8x.png").as_posix() in text(part)

    assert images(pose)[0].size == (256, 256)
    assert "torso=20" in text(pose) and "passed:" in text(pose)

    width, height = images(anim)[0].size
    assert width > 6 * 256 and height > 256  # the strip with the 6 frames
    assert text(anim).count("frame ") >= 6 and "frame 5" in text(anim)
    assert "base_walk.gif" in text(anim) and "passed:" in text(anim)

    assert "0 errors, 0 warnings, 20 accepted" in text(checking)
    assert no_ref.isError and "approve" in text(no_ref)
    assert "base_walk.png" in text(approved)
    assert images(sheet)[0].size[0] > 2 * 256 and "problems:" in text(sheet)
    assert "enemy.toml" in text(variation)
    assert (tmp_path / "dest" / "enemy_idle.png").is_file()
    assert "enemy_idle.json" in text(exported)


@pytest.mark.parametrize(
    "tool, extra, excerpt",
    [
        ("render_part", {"name": "nothing"}, "parts/nothing.toml"),
        ("render_pose", {"character": "base", "bones": {"tail": 1}}, "tail"),
        ("render_animation", {"character": "base", "animation": "fly"}, "anims/fly.toml"),
        ("export", {"destination": "x", "target": "godot"}, "no export for it yet"),
        ("init_project", {}, "already exists"),
    ],
)
def test_error_becomes_a_message_without_a_traceback(game, tool, extra, excerpt):
    result = call(tool, folder=str(game), **extra)
    assert result.isError
    assert excerpt in text(result)
    assert "Traceback" not in text(result) and "internal pixelrig error" not in text(result)


def test_broken_toml_points_at_file_and_line(game):
    replace_in_file(game / "parts" / "head.toml", '"..HHHHHH..",', '"..HHHHHH.",')
    validation, render = converse(
        ("validate", {"folder": str(game)}),
        ("render_pose", {"folder": str(game), "character": "base"}),
    )
    assert not validation.isError and "parts/head.toml:13:" in text(validation)
    assert render.isError and "parts/head.toml:13:" in text(render)


def test_relative_path_is_resolved_from_the_current_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = call("init_project", folder="art")
    assert (tmp_path / "art" / "project.toml").is_file()
    assert (tmp_path / "art" / "project.toml").as_posix() in text(result)


def test_entry_point_pixelrig_mcp():
    pyproject = tomllib.loads(Path(ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"]["pixelrig-mcp"] == "pixelrig.mcp_server:main"
