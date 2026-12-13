# PixelRig design

## Principle

The AI decides **what** (shapes, poses, timing); the code guarantees **how** (grid, palette,
outline, light, rotation, assembly). Consistency never depends on the model's memory. Style
rules are never put in prompts: they go into the engine or the linter.

## Why small parts

Language models are fairly accurate on grids up to 16x16 and degrade quickly beyond that, and
they struggle to keep a character identical across separately drawn frames. So a character is
never drawn whole: it is composed from small parts attached to a skeleton, and animation comes
from moving that skeleton. References: [PIXL](https://github.com/SimplyLiz/PIXL),
[PixelBench](https://arxiv.org/pdf/2611.02540),
[Sprite Sheet Diffusion](https://arxiv.org/abs/2412.03685v2),
[Asset Forge](https://matthewdeaves.github.io/assetforge).

## Pipeline

```
TOML files -> validate -> material matrix per part -> rotate -> shade per part
           -> assemble by z -> inner and outer outline -> palette colors -> linter -> export
```

The file formats are documented in [guide.md](../src/pixelrig/guide.md), which the MCP server
also serves to the model.

## Rendering rules

- **Materials, not colors.** Parts store material ids; each material has a 3-tone ramp
  (shadow, base, light). Rotation works on ids, so no new color can appear.
- **Light** is per part, after rotating: a pixel with more empty neighbours on the light side
  gets the light tone, on the opposite side the shadow tone. Only empty pixels count as edges,
  so one part's tones never depend on another part moving.
- **Extras:** optional cast shadow per material, orphan tone cleanup, filling of closed pockets
  up to 3 pixels, one tone darker behind the body (`z < 0`), inner outline where a part
  overlaps a lower one.
- **Outline:** none, black, or selective (the neighbouring material's shadow, darkened).
- **Rotation** is RotSprite-like (8x subsampling, majority vote). Under 10 degrees the part only
  shifts by 1 pixel. Detail pixels (eyes, buckles) are rotated as points so they never vanish
  and stay inside the silhouette.
- **Whole pixels only.** No sub-pixel positions, no color interpolation.

Each module's docstring holds the exact rules: `render.py`, `rig.py`, `anim.py`, `lint.py`.

## Code layout

| Module | Role |
| --- | --- |
| `loader.py` | Reads and validates the TOML files; errors carry file and line |
| `render.py` | Shading, outline, colors |
| `rig.py` | Kinematics, rotation, assembly |
| `anim.py` | Keyframes and interpolation |
| `export.py` | PNG, spritesheet, JSON, GIF, review sheets |
| `lint.py` | Checks, accepted warnings, approve and review |
| `project.py` | Init, validate, variations, game export |
| `cli.py`, `mcp_server.py` | Thin interfaces over the same core functions |

## Linter rules of thumb

A check that could not run is reported as "did not run", never as passed. Errors cannot be
accepted; a warning can, in `lint.toml`, naming the check and the part. The review cycle is
capped at 3 rounds before a person looks.

## Roadmap

- Back view (front, side and mirroring exist).
- Equipment as extra layers; a library of approved parts.
- Bridge from image-generation models (grid cleanup, cut into parts).
- Normal-based lighting.
- More export targets (Godot, Aseprite).
