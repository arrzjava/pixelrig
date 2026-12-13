"""LÖVE example: the assets are up to date and main.lua runs against a fake `love`.

The Lua test needs the lupa package: ``uv run --with lupa pytest tests/test_love.py``.
Without it, it is skipped. Nothing here replaces opening the example in real LÖVE.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from conftest import EXAMPLE, ROOT
from pixelrig.anim import render_animation

LOVE = ROOT / "examples" / "love"

FAKE = """
calls = { texts = {}, quads = {} }
local image = { setFilter = function(_, a, b) calls.filter = a .. "," .. b end,
                getDimensions = function() return 192, 32 end }
love = {
  filesystem = { read = read_file },
  event = { quit = function() calls.quit = true end },
  graphics = {
    newImage = function() return image end,
    newQuad = function(x, y) return x end,
    setBackgroundColor = function() end,
    getWidth = function() return 800 end,
    getHeight = function() return 600 end,
    draw = function(_, quad) calls.quads[#calls.quads + 1] = quad end,
    print = function(text) calls.texts[#calls.texts + 1] = text end,
  },
}
"""


@pytest.mark.parametrize("name", ["idle", "walk"])
def test_love_spritesheet_is_up_to_date(name):
    r = render_animation(EXAMPLE, "hero", name)
    sheet = np.array(Image.open(LOVE / f"hero_{name}.png").convert("RGBA"))
    assert np.array_equal(sheet, np.concatenate([f.rgba for f in r.frames], axis=1))


def test_main_lua_plays_and_switches_animation():
    lupa = pytest.importorskip("lupa")
    lua = lupa.LuaRuntime(unpack_returned_tuples=True)
    lua.globals().read_file = lambda name: (Path(LOVE) / name).read_text(encoding="utf-8")
    lua.execute(FAKE)
    lua.execute(f'package.path = "{LOVE.as_posix()}/?.lua;" .. package.path')
    lua.execute((LOVE / "main.lua").read_text(encoding="utf-8"))
    love, calls = lua.globals().love, lua.globals().calls

    def draw():
        love.draw()
        return calls.texts[len(calls.texts) - 1]

    love.load()
    assert calls.filter == "nearest,nearest"
    assert draw().startswith("idle  frame 0/3")
    love.update(0.3)  # 4 fps
    assert draw().startswith("idle  frame 1/3")
    love.update(1.0)  # wrapped around
    assert draw().startswith("idle  frame 1/3")
    love.keypressed("right")
    assert draw().startswith("walk  frame 0/5")
    love.update(0.45)  # 10 fps
    assert draw().startswith("walk  frame 4/5")
    assert calls.quads[len(calls.quads)] == 4 * 32
    love.keypressed("left")
    assert draw().startswith("idle  frame 0/3")
