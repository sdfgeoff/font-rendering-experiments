# GPU Text Rendering Lab

An experimental Rust/`glow` laboratory for comparing GPU text rendering methods from a common TTF input and identical workloads. The project will compare a bitmap baseline, SDF, a Slug-inspired direct-curve method, and a new hybrid analytic method.

## Implemented approaches

1. `approaches/bitmap`: a conventional 48 px grayscale alpha atlas. It uses one `R8` texture, a compact 32-byte instance per visible glyph, and one instanced draw. It is intentionally resolution-dependent and exposes blur at large scales as a baseline.
2. `approaches/sdf`: a 64 px single-channel signed-distance atlas built with an exact Euclidean distance transform and shaded with `fwidth`-based screen-space antialiasing. Its padded fields cost more atlas memory but preserve edges over a wider scale range.

The comparison shell loads a TTF, builds deterministic size-ladder and large Lorem Ipsum workloads, initializes a `glow` OpenGL context, and reports the GL implementation plus common input metrics.

## Run

```sh
cargo run --release -p text-render-lab
cargo run --release -p text-render-lab -- --font /path/to/font.ttf
```

The default font search covers common Linux, macOS, and Windows locations.

## Measurement contract

Every approach receives the same positioned glyph stream. It must explicitly account for allocated GPU buffers and textures and report CPU prepare/submit time, asynchronous GPU timer-query duration, glyph count, draw calls, and triangles. Source TTF bytes are tracked separately from VRAM.

## Automated rendering validation

`cargo test --workspace` creates a windowless OpenGL pbuffer, renders bitmap and SDF output off-screen, reads the framebuffer back, and checks visible coverage, opaque interiors, antialiased edges, and plausible cross-renderer coverage. It does not open or move desktop windows.
