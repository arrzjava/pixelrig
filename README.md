# PixelRig

A CLI and MCP server that lets AI models create **consistent** pixel art characters and
animations by describing them in text, instead of drawing frame after frame pixel by pixel.

![A knight, a wizard and an orc made with PixelRig](docs/images/lineup.png)

| Knight | Wizard | Orc |
| :---: | :---: | :---: |
| ![Knight walking](docs/images/knight_walk.gif) | ![Wizard walking](docs/images/wizard_walk.gif) | ![Orc walking](docs/images/orc_walk.gif) |
| ![Knight attacking](docs/images/knight_attack.gif) | ![Wizard attacking](docs/images/wizard_attack.gif) | ![Orc attacking](docs/images/orc_attack.gif) |

**The AI decides what. The code guarantees how.** The model writes small TOML files (parts of up
to 16x16, a skeleton, keyframes). The engine does the rest the same way every time: locked
palette, rotation without blur, automatic light, shadow and outline, assembly, and a linter that
tells the model what to fix. The arm in frame 1 and in frame 12 is the same file, only rotated.

- [Install](#install)
- [Quick start](#quick-start)
- [Use it from an AI (MCP)](#use-it-from-an-ai-mcp)
- [Make your own character](#make-your-own-character)
- [Project files](#project-files)
- [The work cycle](#the-work-cycle)
- [Use the result in a game](#use-the-result-in-a-game)
- [Command reference](#command-reference)

## Install

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/arrzjava/pixelrig
cd pixelrig
uv sync
uv run pixelrig --help
```

## Quick start

Run these from the `pixelrig` folder:

```sh
uv run pixelrig init my-art                  # palette, humanoid rigs, base character
uv run pixelrig validate -p my-art
uv run pixelrig anim base walk -p my-art     # spritesheet, JSON, GIF and review strip
uv run pixelrig check -p my-art              # linter
```

Open `my-art/output/base_walk.gif` to see the character walking.

`init` gives you a front-view character (`base`, animations `idle` and `walk`), the same one
from the side (`base_side`, animations `idle_side`, `walk_side` and `attack_side`) and its
mirrored other side (`base_left`). It never overwrites a file that already exists.

## Use it from an AI (MCP)

This is the main way to use PixelRig: you ask for a character, the model writes the files and
calls the tools. For Claude Code, register the server once, from any folder:

```sh
claude mcp add --scope user pixelrig -- uv run --project /path/to/pixelrig pixelrig-mcp
```

Other MCP clients can run the same `uv run --project ... pixelrig-mcp` command over stdio. Then,
in your game's folder, ask for something like:

> Create a goblin with a walk and an attack animation.

The model calls the `guide` tool first, which explains the file formats and the work cycle
([guide.md](src/pixelrig/guide.md)). Some tips:

- Look at the GIF yourself and say what is wrong in plain words ("the club is hidden behind
  the arm", "the attack has no impact").
- Approve a result only when you like it. Later changes are then compared against it.
- Ask for the view your game needs: front, side, or both.

## Make your own character

The same thing by hand. It helps to understand what the model is doing. Start from the project
created in the quick start and make a ranger with a hood.

**1. A new color.** Add a material to `[palette]` in `my-art/project.toml`, as three tones
`[shadow, base, light]`:

```toml
forest  = ["#23402c", "#3b6644", "#5f9160"]
```

**2. A new part.** Create `my-art/parts/head_hood.toml`. Each letter is a material, `.` is
transparent. Draw only the shape: outline, light and shadow are computed.

```toml
[part]
name = "head_hood"
size = [10, 10]
pivot = [5, 9]                 # the neck: the point attached to the bone

[legend]
G = "forest"
S = "skin"
E = "eye"
s = "skin"                     # lowercase: always in shadow

[shape]
grid = [
  "...GGGG...",
  "..GGGGGG..",
  ".GGGGGGGG.",
  "GGGGGGGGGG",
  "GGSSSSSSGG",
  "GSSESSESSG",
  "GSSSSSSSSG",
  ".GSSSSSSG.",
  "..GSSSSG..",
  "...ssss...",
]
```

**3. The character.** Create `my-art/characters/ranger.toml`. It reuses the base body, takes
the new head and repaints every `cloth` pixel with `forest`:

```toml
[character]
name = "ranger"
rig = "humanoid"

[parts]                        # bone = file in parts/
hips = "hips_basic"
torso = "torso_tunic"
head = "head_hood"
arm_r = "arm"
forearm_r = "forearm"
arm_l = "arm"
forearm_l = "forearm_l"
leg_r = "leg"
leg_l = "leg"

[colors]
cloth = "forest"
```

**4. An animation.** Create `my-art/anims/wave.toml`. You write only the key frames, with
angles in degrees (positive is clockwise); the engine fills in the frames between them.

```toml
[animation]
name = "wave"
rig = "humanoid"
frames = 8
fps = 8
loop = true
interpolation = "smooth"

[[key]]
frame = 0
bones = { arm_r = -110, forearm_r = -40 }

[[key]]
frame = 4
bones = { arm_r = -110, forearm_r = -80 }
```

**5. Render and check.**

```sh
uv run pixelrig render character ranger -p my-art   # one still image
uv run pixelrig anim ranger wave -p my-art
uv run pixelrig anim ranger walk -p my-art          # animations work on any character of the rig
uv run pixelrig check ranger -p my-art
```

If a TOML file has a mistake, the error names the file, the line and what was expected.

## Project files

```
my-art/
  project.toml   frame size, palette, outline and light
  parts/         one drawing per file: head, arm, sword...
  rigs/          the skeleton: bones, parents, positions, draw order
  characters/    which part goes on which bone, and color swaps
  poses/         base angles of each bone
  anims/         key frames
  lint.toml      linter warnings you accepted on purpose
  reference/     approved results
  output/        everything that is generated
```

- **Views.** Front and side are separate drawings, each with its own parts and rig. Left is
  made from right with `mirror_of`, so the light stays on the same side.
- **Bigger characters.** `base_size` in `project.toml` sets the frame (32x32 by default). The
  [showcase](examples/showcase) uses 48x48 and a rig with extra bones for a crest, a cape and
  what each hand holds.
- **Frame limit.** The whole figure, outline included, must fit inside the frame in every
  frame of every animation.

The full format of each file is in [guide.md](src/pixelrig/guide.md).

## The work cycle

```
write TOML -> validate -> render -> anim -> check -> approve -> export
```

- `check` runs the linter: colors outside the palette, parts that change size, loose pixels,
  holes in the outline, figures leaving the frame, loops that jump, flicker and more. It exits
  with code 1 on errors; warnings do not fail.
- A warning is either fixed or, if it is on purpose, accepted in `lint.toml`:

  ```toml
  [[accept]]
  check = "flicker"        # required
  part = "torso"           # required: the bone
  animation = "walk"       # optional
  reason = "inner outline"
  ```

- `approve <character> <animation>` saves the current frames as the reference. After a change,
  `review <character> <animation>` shows the reference and the new result side by side.

## Use the result in a game

```sh
uv run pixelrig export ranger walk -p my-art -d path/to/game
```

This writes `ranger_walk.png` (the spritesheet) and `ranger_walk.json`, with `frame_size`,
`frames`, `columns`, `fps` and `loop`. Leave out the names to export everything. The only target
for now is [LÖVE](https://love2d.org/); [`examples/love`](examples/love) is a small program that
plays the files (`love examples/love`), and `main.lua` shows how to load them. The PNG and JSON
are simple enough to read from any engine.

## Command reference

Every command that works on a project takes `--project` / `-p` (default: the current folder).
Run `uv run pixelrig <command> --help` for all options.

| CLI | MCP tool | What it does |
| --- | --- | --- |
| `init <folder>` | `init_project` | Creates a project from the templates, never overwriting |
| `validate` | `validate` | Checks every TOML, with file and line for each error |
| `render part <name>` | `render_part` | Draws one part (PNG, scaled preview, ASCII) |
| `render character <name>` | `render_pose` | Assembles a character in a pose (`--pose`, `--bone arm_r=-30`) |
| `anim <character> <anim>` | `render_animation` | Spritesheet, JSON, GIF and review strip |
| `check [character] [anim]` | `check` | Runs the linter |
| `approve <character> <anim>` | `approve` | Saves the current frames as the reference |
| `review <character> <anim>` | `review_sheet` | Reference and new result side by side |
| `vary <character> --colors cloth=pants --name x` | `create_variation` | Same character with other colors |
| `export [character] [anim] -d <folder>` | `export` | Spritesheet and JSON for the game |

## Examples

- [`examples/showcase`](examples/showcase): the knight, wizard and orc above, at 48x48, each
  with idle, walk and attack.
- [`examples/hero`](examples/hero): a 32x32 project with front, side and mirrored views.
- [`examples/love`](examples/love): a LÖVE program that plays the exported spritesheets.

```sh
uv run pixelrig anim knight attack -p examples/showcase
```

## Development

```sh
uv run --with lupa pytest     # lupa is only needed for the Lua test
```

How the engine works and why: [docs/design.md](docs/design.md).

## Status

Early. Front and side views (with mirroring) work; the back view, equipment layers, a part
library and an image-AI import bridge are not done yet.

## License

[MIT](LICENSE)
