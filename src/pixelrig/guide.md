# PixelRig guide

You write TOML files with your own file tools. The PixelRig tools only validate, render, check
and export. The engine computes outline, light, shadow, rotation and assembly: you decide
shapes, poses and timing.

## Getting started

`init_project` on a folder without a project creates a complete front-view `base` character
(rig `humanoid`, pose `idle`, animations `idle` and `walk`), the same from the side
(`base_side`, rig `humanoid_side`, animations `idle_side`, `walk_side` and `attack_side`) and
the mirrored other side (`base_left`). For a new character, start from it: write new parts and a
`characters/<name>.toml` that uses them. If the project already exists, read its files before
writing.

```
project.toml  parts/  rigs/  characters/  poses/  anims/  lint.toml  reference/  output/
```

## Cycle

1. Write or change the TOML files.
2. `validate`. Fix the errors (they come with file and line) and repeat.
3. `render_part` for each new part; `render_pose` to see the assembled character.
4. `render_animation`, then `check`.
5. `review_sheet` (once there is an approved reference) and LOOK at the image. Without a
   reference, look at the strip from `render_animation`.
6. Ask yourself: does the silhouette read well at real size? Is it the same character as the
   reference? Does the movement have anticipation, impact and recovery?
7. At most 3 rounds of fixes. After that, show the result to the user.
8. `approve` only when the user approves. `export` takes the result to the game.

## project.toml

```toml
[project]
name = "My Game"
base_size = [32, 32]

[style]
outline = "selective"    # none | black | selective
light = "top-left"       # top, bottom, left, right and the diagonals
preview_scale = 8

[palette]                # each material: [shadow, base, light]
skin = ["#a8624a", "#d9906a", "#f2c09b"]
hair = { ramp = ["#3b2027", "#5e3440", "#8a5060"], casts_shadow = true }
eye = { ramp = ["#14101a", "#14101a", "#14101a"], detail = true }
```

The created project has the materials `skin`, `hair`, `cloth`, `metal`, `eye`, `pants` and
`leather`. A new color is a new material in `[palette]` (e.g. `skin_goblin`). `casts_shadow`
darkens the pixel of another material right below. `detail` is for 1-pixel things (eye,
buckle): rotation never erases them.
Eye and buckle always stay inside the silhouette: drawn on the border, the engine moves them to
the nearest inner pixel. Only a detail that crosses the part (blade, ring) may touch empty space.

## parts/<name>.toml

```toml
[part]
name = "head"
size = [10, 10]          # width, height; draw at most 16x16
pivot = [5, 9]           # the point attached to the bone (here, the neck)

[legend]
S = "skin"
H = "hair"
E = "eye"
s = "skin"               # lowercase: tone locked in shadow (neck)

[shape]
grid = [
  "..HHHHHH..",
  ".HHHHHHHH.",
  "HHHHHHHHHH",
  "HHSSSSSSHH",
  "HSSSSSSSSH",
  "HSSESSESSH",
  ".SSSSSSSS.",
  ".SSSSSSSS.",
  "..SSSSSS..",
  "...ssss...",
]
```

`.` is transparent. Draw only shape and material: no outline, light or shadow. Leave 1 or 2
spare pixels at the pivot, on the parent bone's side, so the joint does not open when rotating.
Another position of the same piece (open hand, tilted head) is another part.

## rigs/<name>.toml

```toml
[[bone]]
name = "hips"
parent = ""              # a single root bone; absolute position in the frame
position = [16, 22]
z = 2

[[bone]]
name = "torso"
parent = "hips"
position = [0, -1]       # relative to the parent's pivot, in whole pixels
z = 3

[[bone]]
name = "head"
parent = "torso"
position = [0, -8]
z = 5
inherits_rotation = false    # follows the parent's position but does not rotate with it
```

Higher `z` draws on top. Negative `z` is behind the body and comes out one tone darker.
Bones of `humanoid`: `hips`, `torso`, `head`, `arm_r`, `forearm_r`, `arm_l`, `forearm_l`,
`leg_r`, `leg_l` (`_r` appears on the right of the screen).

## characters/<name>.toml

```toml
[character]
name = "goblin"
rig = "humanoid"

[parts]                  # bone = file name in parts/
torso = "torso_tunic"
head = "head"
arm_r = "arm"

[colors]                 # part material = material that replaces it
cloth = "pants"
```

`create_variation` makes an identical character with other `[colors]`.

## poses/<name>.toml

```toml
[bones]                  # degrees per bone; positive is clockwise; missing ones are 0
arm_r = -20
torso = 10
```

Below 10 degrees the part does not rotate: it only slides up to 1 pixel. At 32x32, moving 1
pixel (`pos`) usually reads better than rotating a little.

## anims/<name>.toml

```toml
[animation]
name = "attack"
rig = "humanoid"         # optional: the animation only applies to this rig
frames = 8
fps = 12
loop = false
interpolation = "smooth" # smooth | linear | step
pose = "idle"            # base pose

[[key]]
frame = 0
bones = { torso = -10, arm_r = -120 }   # degrees, added to the base pose

[[key]]
frame = 3
bones = { torso = 15, arm_r = 40 }
pos = { torso = [1, 0] }                # pixels; carries the children along
z = { arm_r = 7 }                       # this segment only
swap = { forearm_r = "forearm" }        # another part, this segment only
hold = 2                                # repeats the key for 2 more frames

[[key]]
frame = 7
pose = "idle"
```

Write only keyframes; the engine fills in the in-betweens. In a loop, the last key goes back to
the first: the last frame must not repeat the first. Always state `rig`: without it, `check`
and `export` try the animation on every character with the same bone names.

## Views and directions

Each view (front, side, back) is a separate drawing: its own parts, rig, character and
animations. The front drawing is never rotated to make a profile. The ready-made side rig is
`humanoid_side`, with the character looking to the RIGHT of the screen. Bones: `hips`, `torso`,
`head`, `arm_front`, `forearm_front`, `weapon`, `arm_back`, `forearm_back`, `leg_front`,
`leg_back` (`_back` is the far side: negative z, comes out darker). The `weapon` bone only shows
if the character gives it a part.

In profile, a positive (clockwise) angle takes an arm or leg that points down to the BACK;
negative takes it to the FRONT (-90 is the arm stretched forward, -180 is up).

The side view says whose it is, so `check` can compare proportions:

```toml
[character]
name = "goblin_side"
rig = "humanoid_side"
view_of = "goblin"       # the front-view character

[parts]
torso = "torso_goblin_side"
head = "head_goblin_side"
leg_front = "leg_goblin_side"
leg_back = "leg_goblin_side"
```

Left comes from right by mirroring. Do not draw the other side or flip the PNG in the game (the
light would flip too): the engine mirrors the shape before shading, and the light stays put.

```toml
[character]
name = "goblin_left"
mirror_of = "goblin_side"    # only name, mirror_of and, if you like, [colors]
```

The mirror uses the same animations as the original (the weapon changes hands with it). For
strikes, do anticipation (weapon back), an impact frame far from the previous one and the
return.

## Frame

The whole figure, outline included, must fit in `base_size`: leave 1 free pixel on each edge,
on every frame. If it does not fit, the error names the part and the pixel.

## Linter

`check` runs: `palette`, `size` (a part that changes size), `silhouette` (height or area that
jumps in the loop), `orphans` (loose pixels), `outline`, `bounds`, `loop` (jump going back to
frame 0), `flicker` (a pixel that changes and goes back without another part entering or leaving
nearby), `detail` (eye or buckle on the border with no inner pixel to fit in), `sheet` (out of
date spritesheet) and `proportions` (in a view with `view_of`: height of head, torso and legs
different from the front-view character). An error must be fixed. A warning is fixed or, if on
purpose, accepted in `lint.toml`:

```toml
[[accept]]
check = "flicker"        # required
part = "torso"           # required: the bone
animation = "walk"       # optional: character, animation, frame, pixel
frame = 1
pixel = [12, 20]
reason = "inner outline"
```

A check shown as "did not run" has not passed: it just does not apply there.
