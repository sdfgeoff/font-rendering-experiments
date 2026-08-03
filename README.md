# GPU Text Rendering Lab

An experimental Rust/`glow` laboratory for comparing GPU text rendering methods from a common TTF input and identical workloads. The project will compare a bitmap baseline, SDF, a Slug-inspired direct-curve method, and a new hybrid analytic method.

## Current state

The comparison shell loads a TTF, builds deterministic size-ladder and large Lorem Ipsum workloads, initializes a `glow` OpenGL context, and reports the GL implementation plus common input metrics. Renderer implementations are added incrementally in separate approach folders.

## Run

```sh
cargo run --release -p text-render-lab
cargo run --release -p text-render-lab -- --font /path/to/font.ttf
```

The default font search covers common Linux, macOS, and Windows locations.

## Measurement contract

Every approach receives the same positioned glyph stream. It must explicitly account for allocated GPU buffers and textures and report CPU prepare/submit time, asynchronous GPU timer-query duration, glyph count, draw calls, and triangles. Source TTF bytes are tracked separately from VRAM.

