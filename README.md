# GPU Text Rendering Lab

An experimental Rust/`glow` laboratory for comparing GPU text rendering methods from a common TTF input and identical workloads. The project will compare a bitmap baseline, SDF, a Slug-inspired direct-curve method, and a new hybrid analytic method.

## Implemented approaches

1. `approaches/bitmap`: a conventional 48 px grayscale alpha atlas. It uses one `R8` texture, a compact 32-byte instance per visible glyph, and one instanced draw. It is intentionally resolution-dependent and exposes blur at large scales as a baseline.
2. `approaches/sdf`: a 64 px single-channel signed-distance atlas built with an exact Euclidean distance transform and shaded with `fwidth`-based screen-space antialiasing. Its padded fields cost more atlas memory but preserve edges over a wider scale range.
3. `approaches/slug`: a clean-room Slug-inspired direct-curve baseline. It stores each unique TTF line/quadratic once in an `RGBA32F` texture, evaluates exact non-zero winding and analytic closest-point roots in the fragment shader, and submits one tight instanced quad per visible glyph. It is resolution-independent; OpenType CFF cubics currently use documented quadratic subdivision.
4. `approaches/hybrid`: the new cell-seeded analytic coverage method. It adds a compact 4×4 winding/edge grid per unique glyph so interior fragments avoid curve work and boundary fragments inspect only nearby edges while retaining analytic, resolution-independent coverage.

The comparison shell loads a TTF, builds deterministic size-ladder and large Lorem Ipsum workloads, initializes a `glow` OpenGL context, and reports the GL implementation plus common input metrics.

## Run

```sh
cargo run --release -p text-render-lab
cargo run --release -p text-render-lab -- --font /path/to/font.ttf
```

The default font search covers common Linux, macOS, and Windows locations.

The application shows every enabled approach side-by-side. Controls select the size-ladder or large Lorem workload, scale the complete workload from 0.25× through 4×, and hide individual renderers for closer inspection. Drop a `.ttf` file onto the window to rebuild every renderer from that font.

## Measurement contract

Every approach receives the same positioned glyph stream. It explicitly accounts for allocated GPU buffers and textures and reports CPU submission time, non-blocking asynchronous GPU timer-query duration, glyph count, draw calls, and triangles. Source TTF bytes are tracked separately from VRAM.

## Automated rendering validation

`cargo test --workspace` creates a windowless OpenGL pbuffer, renders every approach off-screen, reads the framebuffer back, and checks visible coverage, opaque interiors, antialiased edges, plausible cross-renderer coverage, and preservation of counters/holes. It does not open or move desktop windows.
