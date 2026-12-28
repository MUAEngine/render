<!--
  SPDX-License-Identifier: MIT
  Copyright (c) 2026 Maifee Ul Asad
-->

# MUA Engine — render

> Author: **Maifee Ul Asad** · License: **MIT**

The rendering subsystem: the RHI abstraction over native graphics APIs, one
crate per backend, and the rendering features built on top.

**Layers L3 and L4.** Depends on `core`; nothing in `core` depends on this.
See the [architecture overview](https://github.com/MUAEngine/docs/blob/main/analysis/04-architecture-overview.md).

---

## Planned crates

| Crate | Layer | What |
|-------|-------|------|
| `mua-rhi` | L3 | Traits and types only. **No backend dependency, links no graphics library.** |
| `mua-rhi-null` | L3 | No-op backend, so core and tooling are testable headless |
| `mua-rhi-gl` | L3 | **OpenGL 4.3 core**, headless via EGL. The compatibility and bring-up path. |
| `mua-rhi-vulkan` | L3 | Vulkan, via `ash` |
| `mua-rhi-metal` | L3 | Metal (macOS) |
| `mua-rhi-d3d12` | L3 | D3D12 (Windows) |
| `mua-render` | L4 | **Frame-graph driven rendering over the RHI** |

Each backend is **feature-gated and independently absent**. A missing Vulkan
SDK degrades to "that backend is unavailable", never to "the build is broken".
This pattern is taken from ezEngine — see the
[teardown](https://github.com/MUAEngine/study/blob/main/teardowns/ezengine.md).

## Design position

**Abstract up, not down.** The RHI sits close to the native APIs: explicit
resource lifetimes, explicit synchronization, multi-threaded command recording,
real descriptor models. Emulating a modern explicit API on top of an
OpenGL-shaped abstraction loses far more than abstracting upward from the
explicit ones.

The cost is verbosity, and it is paid here at L3. Convenience lives at L4, never
by weakening L3.

Full reasoning, including why `wgpu` was considered and declined:
[ADR-0007](https://github.com/MUAEngine/docs/blob/main/adr/0007-rhi-and-backend-selection.md).

## The frame graph

Resource state is owned by the frame graph in `core`, exclusively — declare,
compile, execute. Barriers and transient-memory aliasing are *derived*, not
hand-written at each call site, which is where most Vulkan bugs come from.

This is also why `wgpu` was declined: it performs its own state tracking, so
the engine would be tracking state on top of a layer already tracking state.

## Build

```bash
make doctor                  # which backends this machine can build
make                         # debug build, available backends only
make test                    # runs against the null backend
make ci
```

## Status

**Working:** `mua-rhi` (traits and types, links no graphics library),
`mua-rhi-null` (headless), `mua-rhi-cpu` (software rasterizer), and
`mua-rhi-gl` (**a real GPU backend**).
50 tests, zero clippy warnings, `make ci` passing.

The software rasterizer is real: perspective-correct, depth-tested,
back-face-culled rasterization of indexed triangles with Lambertian shading.
Its 13 integration tests assert on **actual pixel values** — a full-screen quad
covers every pixel, a half-screen triangle covers 45–55% of the target, the
nearer surface survives regardless of draw order, geometry behind the camera
does not wrap around, and the same scene renders byte-identically twice.

### The GL backend is real, and checked against the oracle

`mua-rhi-gl` creates a surfaceless EGL context and renders to framebuffer
objects, so it needs a GPU but **no display** — which is what lets `make ci`
exercise a real GPU path. Verified on an NVIDIA RTX 3060, GL 4.3 core.

Its shader's lighting model is the same calculation as the software
rasterizer's, and the parity tests render the same scene on both and compare
coverage, centroid placement and mean per-channel difference.

That caught a real bug on first run: the vertex stage flipped Y *and* readback
flipped rows, which cancelled out and returned a vertically mirrored image. The
centroids came out 7.8 pixels apart, symmetric about the image centre. Without
an oracle that is the kind of defect you find months later from a screenshot.

GL is also **honestly ceiling-limited** — `capabilities()` reports no
multi-threaded recording and no bindless, because GL has one implicit context
and no descriptor model. It does not pretend otherwise.

### Vulkan: rendering works

`mua-rhi-vulkan` implements `Device`: buffers, images, render passes, a cached
graphics pipeline, command recording, submission, and readback. **It renders,
and the output matches the software rasterizer.**

```
vulkan 1.4.325 — NVIDIA GeForce RTX 3060 (discrete, 12288 MB device-local)
vulkan vs cpu: coverage 4504/4503, mean diff 0.00/255
```

One pixel of difference across the whole frame. That mattered more than usual
here: **this machine has no `VK_LAYER_KHRONOS_validation`**, so Vulkan API
misuse is silent — no error, no message, just wrong output. The oracle is the
only check there is, which is exactly the role ADR-0010 gave it.

Shaders compile with **`naga`**, not `glslc` or `shaderc`. That is deliberate:
`naga` is pure Rust, so building this backend needs no Vulkan SDK and no system
package. Anyone who can run `cargo build` can build it. Compiling at build time
rather than checking in `.spv` blobs keeps the GLSL as the single source of
truth.

Vulkan's conventions — `[0,1]` clip depth, top-left framebuffer origin — are
the ones the engine adopted, so this shader does **no** conversion where the GL
one remaps `z` and the readback flips rows.

**Honest limits, all stated in the source:**

- **Offscreen only.** No swapchain, so nothing presents to a window yet.
- **Submit-and-wait per operation.** Correct, but the CPU and GPU never
  overlap. Real pipelining needs frames in flight and semaphores, which is the
  frame graph's job.
- **One allocation per resource.** Drivers cap total allocations (often 4096).
  A suballocator is separate work, and doing it badly is worse than not yet.
- **A conservative all-stages barrier** rather than tight stage masks, until
  the frame graph can derive them from pass declarations.
- **Framebuffers leak until the device drops.**

### Vulkan device selection

`probe()` reports capabilities derived from the device's real limits, not a
hardcoded table, and does it **without creating a device** — which is what
runtime backend ranking needs.

```
vulkan 1.4.325 — NVIDIA GeForce RTX 3060 (discrete, 12288 MB device-local)
vulkan: llvmpipe (LLVM 20.1.2, 256 bits) (cpu, API 1.4.318)
```

Queue selection prefers *dedicated* compute and transfer families, because
those are the ones that genuinely overlap with rendering — and falls back to a
single family, because integrated GPUs commonly expose exactly one and code
that assumes otherwise deadlocks there.

### Texture sampling, on the oracle first

`Device::upload_texture` and `Device::draw_indexed_textured` are additive, with
default implementations: the upload refuses, and the textured draw **ignores the
texture and draws untextured**. A backend without a sampler path says so in
`Capabilities::texture_sampling` rather than accepting the upload and quietly
drawing black, which looks like a broken texture instead of a missing feature.

The CPU rasterizer implements both. It samples **bilinearly, wrapping** —
deliberately, because it is the oracle: GL and Vulkan filter linearly by default
and glTF's default sampler repeats, so an oracle that disagreed with every real
backend by construction could not tell a filtering difference from a bug.

Three details that each have a test: the half-texel offset, without which the
whole image shifts by half a texel — invisible on a photograph, obvious on a
checkerboard; wrapping through `rem_euclid`, because a negative UV cast to an
unsigned index reads out of bounds or lands on the wrong side; and refusing to
sample a depth texture, since reinterpreted float bits make a plausible-looking
image, which is worse than an error.

**GL samples too, and is checked against the oracle doing it** — mean
difference under 16/255 on a stretched checkerboard, with the centroids within
two pixels. A flipped V coordinate looks exactly like that centroid test
failing, which is the point of measuring placement separately from colour.

`TextureFilter` is per texture: `Linear` by default, `Nearest` for pixel art,
honoured by both backends. A test asserts nearest produces **exactly** the
texture's two colours — a backend that quietly ignores the request gives a
blurred sprite, and no amount of art direction fixes that.

Two upload details that are silent corruption rather than errors when missed:
`UNPACK_ALIGNMENT` is set to 1, or any texture whose row length is not a
multiple of four reads padding that is not there; and the sampler uniform is the
texture *unit*, not the texture name — getting that wrong gives a black model.

**Vulkan does not sample yet** and advertises that.

## `mua-sprite`: the 2D half

A crosshair, an ammo count, a frame-time readout and a pixel-art platformer are
the same problem — **a lot of textured quads, in one draw call, in pixel
coordinates.**

It produces `Vertex` arrays, not GPU calls, so it links no graphics API and is
tested without one (invariant I2).

| Piece | What it does |
|-------|--------------|
| `Camera2d` | `(0,0)` top-left, one unit per pixel. **The Y flip lives in this one matrix**, because a flip applied twice is invisible until something is off-centre |
| `SpriteBatch` | Quads, sprites, rectangles, borders and text into one vertex buffer |
| `Atlas` | Named or grid regions in pixels, converted to UVs once, against the one place that knows the texture size |
| `Font` | A 5×7 built-in font covering ASCII 32–126, or somebody else's grid sheet |
| `Clip` / `Animator` | Frame animation: loop, once, ping-pong |

### The font is built in, and deliberately not good typography

Every HUD needs text, and a real text stack is a rasterizer, a shaper, kerning
tables and a glyph atlas — which
[`mua-gui`](https://github.com/MUAEngine/gui) explicitly declines to own. A
5×7 bitmap font is none of those and covers a score counter, an ammo count and
a debug overlay, which is what the engine needs today. When real text matters,
a sheet baked by a real rasterizer drops into the same `Font` API.

`Font::build_texture` renders the glyphs as white on **transparent black** —
transparent *white* haloes under linear filtering, while `[0,0,0,0]` blends
correctly under both.

### Details with tests, because each reads as a different bug

- **Quads index their own vertices.** The classic batching bug draws every quad
  on top of the first, which looks like nothing was added.
- **Winding is counter-clockwise *after* the camera flip**, or a 2D batch
  vanishes under back-face culling.
- **Depth 0 is inside the clip range**, or every sprite is culled — which also
  looks like an empty batch.
- **A space advances the pen without emitting a quad**, or `A B` renders as
  `AB`.
- **`measure` returns the widest line**, not the sum; the obvious version sends
  right-aligned HUDs off the screen.
- **A sprite index past the end of the atlas is dropped**, because an animation
  that outruns its sheet should lose a frame rather than the process.
- **Ping-pong does not repeat the end frames**, which would read as a hitch.
- **A non-finite `dt` does not freeze an animator** — one `NaN` would otherwise
  poison `elapsed` permanently.

### Billboards: quads in world space that face the camera

A muzzle flash, an impact spark, an explosion, a health bar, a distant tree.
`BillboardBatch` is separate from `SpriteBatch` because its vertices are in
**world** space and are drawn with the scene's view-projection — mixing them
into one batch means one of the two gets the wrong matrix, which works until the
camera moves.

| Decision | Why |
|----------|-----|
| Two facings: **spherical** and **cylindrical** | An explosion has no up. A tree does — a spherical one tips over when the camera looks down at it, and a forest of tipping trees is unmistakable |
| The camera basis is extracted **once per frame** | It is a transpose and three reads; doing it ten thousand times is ten thousand times more than once |
| The basis comes from the view matrix's **rows** | A view matrix maps world to camera, so its rows are the camera's world axes. Reading the columns gives a basis that looks plausible and is wrong the moment the camera rotates |
| Corners wind **counter-clockwise seen from the camera** | A billboard wound the other way is invisible under back-face culling, and that is how most of them are first written |
| The normal faces the viewer | Or a lit backend leaves every explosion in shadow |
| `sort_back_to_front` is **opt-in** | Transparent billboards blend wrongly near-to-far — the near one writes first and the far one blends on top of it. Depth testing does not fix that; depth *sorting* does. Opaque ones do not need it |

### The frame graph drives the RHI

`mua-render` is the layer that was missing: the frame graph decided what runs
and the RHI knew how to execute, and nothing connected them.

```rust
let mut frame = renderer.begin_frame(1920, 1080);
let color = frame.create_texture("color", 1920, 1080, TextureFormat::Rgba8Unorm);
let depth = frame.create_texture("depth", 1920, 1080, TextureFormat::Depth32Float);

frame.add_pass("clear").writes(color).clear(ClearValue::BLACK);
frame.add_pass("scene").reads(color).writes(color).depth(depth)
     .draw(vertices, indices, mvp, CullMode::Back);

renderer.execute(frame, &[color])?;
```

A culled pass **never touches the device**, and its texture is never
allocated — a debug overlay that nobody consumes costs nothing, with no `if`
at the call site. Transient textures with disjoint lifetimes share an
allocation. `Renderer<D: Device>` is generic, so the whole thing costs nothing
at the seam.

10 integration tests on the software rasterizer, asserting on **actual
pixels** — the only way to tell the graph produces a correct image rather than
merely a plausible schedule.

**Three bugs this integration exposed**, none of which showed up in unit tests
of either side:

1. The builder emitted `reads` and `writes` on one texture as two separate
   declarations, which the graph correctly flagged as two ambiguous writers. A
   pass doing both is a read-modify-write.
2. The graph built its writer chain in **declaration order**, so a pass that
   modifies a resource could be ordered before the pass that produces it.
3. A reader inside a writer chain was pointed at the **last** writer overall,
   making it depend on a pass that runs after it — reported, correctly, as a
   cycle.

### Metal and D3D12 are stubs, deliberately

[`mua-rhi-metal`](crates/mua-rhi-metal) and
[`mua-rhi-d3d12`](crates/mua-rhi-d3d12) compile, implement `Device`, and
return `Unsupported` from every call. They claim **no** capabilities — a stub
advertising Vulkan-like features would make callers take code paths it cannot
execute.

They are stubs because Metal needs a Mac and D3D12 needs Windows. Writing
either blind produces code that compiles and has **never executed**, validated
by nothing — which is exactly the failure mode the Vulkan work avoided by
checking against the software rasterizer, where the oracle caught a double
Y-flip on the first run. There is no equivalent check for code that cannot be
run at all.

What each stub does carry is the **work enumerated**, in order, with the
conventions that are easy to get wrong written down before anyone starts:

- Both have `[0, 1]` clip depth and a top-left framebuffer origin, matching the
  engine — so neither needs the depth remap or row flip the **GL** backend
  does. GL is the odd one out, and knowing that up front saves the Y-flip bug
  twice.
- Both default to clockwise front faces where the engine winds
  counter-clockwise.
- D3D12 readback needs 256-byte row-pitch alignment, so its staging buffer is
  **not** `width * height * 4` the way it is everywhere else. That is the
  detail most likely to be missed.
- `naga` already has `msl-out` and `hlsl-out`, so the existing build-script
  shader path carries over to both.

**Not yet written:** a Vulkan swapchain, and the two stubs above.

Sequencing is deliberate, to control risk R3. GL comes first as the
compatibility and bring-up backend
([ADR-0010](https://github.com/MUAEngine/docs/blob/main/adr/0010-configurable-backend-matrix.md)),
then Vulkan at `2027.03`. Metal and D3D12 begin at `2027.09`, once the RHI has
been loaded by real work and is unlikely to churn — writing three backends
against an unproven abstraction would mean rewriting three backends.

## Why there is a software rasterizer

Not as a fallback for slow machines; it is far too slow for that.

1. **It is the correctness oracle.** GPU backend output is compared against it,
   so "the triangle looks wrong on Vulkan" becomes a testable claim.
2. **It always works** — no driver, no SDK, no GPU, no display — so the render
   path is covered by `make ci` on any machine. With no hosted CI
   ([ADR-0005](https://github.com/MUAEngine/docs/blob/main/adr/0005-no-github-actions-local-ci.md))
   that is the only automated coverage this layer gets.
3. **It is readable.** The whole pipeline is a few hundred lines of plain
   arithmetic, so what a GPU does opaquely can be inspected here.

## Open question

**Shader authoring is not yet decided** — one source language cross-compiled per
backend, versus per-backend sources. ezEngine ships three shader compilers,
which is the honest cost of three bytecode formats. Deferred to an ADR in this
repository once there is a renderer to decide it against.

## Documentation

[Architecture](https://github.com/MUAEngine/docs/blob/main/analysis/04-architecture-overview.md) ·
[ADR-0007](https://github.com/MUAEngine/docs/blob/main/adr/0007-rhi-and-backend-selection.md) ·
[Performance model](https://github.com/MUAEngine/docs/blob/main/analysis/06-performance-model.md) ·
[Requirements](https://github.com/MUAEngine/docs/blob/main/analysis/03-requirements.md)
