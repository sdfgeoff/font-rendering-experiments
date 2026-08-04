# GPU text rendering results

Results captured on 2026-08-04. They are a point-in-time comparison on one GPU, not universal performance claims.

## Methods compared

1. **Bitmap atlas:** 48 px grayscale coverage, one `R8` atlas, 32-byte instances.
2. **SDF atlas:** 96 px continuous-outline signed distances, one `R16F` atlas with a 12 px band, derivative antialiasing, and 32-byte instances. Distances use analytic closest points on the original TTF lines and quadratics rather than an EDT of thresholded raster coverage.
3. **Slug bands:** a paper/reference-guided implementation of Eric Lengyel's Slug coverage algorithm. Sixteen horizontal and vertical bands select sorted quadratic curves for early exit; the shader analytically integrates two axial coverage estimates. Unique-glyph metadata keeps repeated instances at 16 bytes. See the [JCGT paper](https://jcgt.org/published/0006/02/02/) and [public reference shaders](https://github.com/EricLengyel/Slug).
4. **Cell-seeded analytic coverage (CSAC):** the new method. A 4×4 object-space grid stores a winding seed and nearby edge list. The vertex shader fetches unique-glyph metadata, so repeated instances are 16 bytes. Boundary fragments solve only local curves; interior/exterior winding starts from the cell seed.

## Large-text benchmark

Command:

```sh
cargo run --release -p text-render-lab --bin benchmark
```

Configuration:

1. Font: DejaVu Sans TTF.
2. Workload: 40 Lorem Ipsum paragraphs, 9,280 input glyph instances and 7,840 visible glyph quads.
3. Target: windowless 1440×900 OpenGL pbuffer.
4. Build: optimized release profile with thin LTO.
5. Sampling: eight warm-up frames and 40 measured frames per renderer.
6. GPU: AMD Radeon Graphics (Renoir, radeonsi/ACO), OpenGL 4.6, Mesa 26.1.5.
7. GPU durations: `GL_TIME_ELAPSED` query p50/p95. CPU submission excludes the explicit synchronization used by the benchmark harness.
8. VRAM: exact application allocations for textures and buffers; driver bookkeeping and source TTF bytes are excluded.

| Renderer | GPU p50 | GPU p95 | CPU submit p50 | VRAM | Draws | Triangles |
|---|---:|---:|---:|---:|---:|---:|
| Bitmap atlas | 0.159 ms | 0.181 ms | 0.001 ms | 309.0 KiB | 1 | 15,680 |
| SDF atlas | 0.233 ms | 0.238 ms | 0.001 ms | 757.0 KiB | 1 | 15,680 |
| **Slug bands** | **3.680 ms** | **3.739 ms** | **0.004 ms** | **159.5 KiB** | **1** | **15,680** |
| Cell-seeded analytic | 5.643 ms | 5.731 ms | 0.007 ms | 163.5 KiB | 1 | 15,680 |

One-time renderer construction is measured separately from frame submission:

| Renderer | One-time build |
|---|---:|
| Bitmap atlas | 28.570 ms |
| SDF atlas | 38.578 ms |
| Slug bands | 1.717 ms |
| Cell-seeded analytic | 1.163 ms |

The continuous SDF builder uses scanline winding and spatially binned distance
candidates. It does not run during `render()`, and layout changes containing
only already-seen glyphs do not rebuild it. Empty glyphs such as spaces are
tracked explicitly so they cannot invalidate the cache.

For this font subset, CSAC stores 404 unique segments, 384 cells, and 2,185 local indices. A fragment sees 5.7 candidate edges on average and 14 at worst.

## Interpretation

1. Bitmap and SDF remain much faster for ordinary 16 px text because their fragment shaders perform one filtered lookup. SDF is still tied to a finite sampling grid, but its samples now encode the continuous outline accurately.
2. Slug is the strongest scale-independent result here. Its banded coverage is 35% below the bitmap baseline's accounted VRAM, though its fragment work is much slower at 16 px.
3. CSAC did not beat Slug: it is 53% slower at p50 and uses 2.5% more VRAM. Reducing the candidate list is not enough to offset exact closest-point cubic solving and cell-seed transport.
4. This negative result is useful: for original-curve rendering, Slug's axial coverage integral is a better primitive than exact signed distance on this GPU and workload. CSAC remains included so the failed trade-off can be inspected and reproduced.
5. Repeated instances are 16 bytes in both analytic renderers. Their acceleration data is stored once per unique glyph, so the analytic VRAM advantage grows with repeated text.

## Quality and scalability evidence

`cargo test --workspace` creates no windows. It renders into an OpenGL pbuffer and reads pixels back.

The suite verifies:

1. Every renderer produces substantial coverage, opaque interiors, and partially covered antialiased edge pixels.
2. SDF output has coverage comparable to the bitmap baseline, guarding against truncated atlas generation or upload. Its unit tests prove subpixel outline changes affect the stored distance, which a thresholded bitmap source could lose.
3. Slug and CSAC preserve the transparent counter of a 300 px “O”.
4. CSAC alpha coverage stays within three mean 8-bit alpha levels of Slug for the mixed size ladder.
5. Targeted 4 px and 4,096 px curve boundaries retain antialiasing; CSAC stays within one mean alpha level of Slug.
6. Bitmap, SDF, Slug, and CSAC all render a complex Japanese `語` glyph from IPA Gothic TTF. The analytic output comparison remains within three mean alpha levels.
7. Compound TrueType outlines are exercised with `Å`, and exact line/quadratic contour closure is unit-tested.

At 192 px, the continuous-outline SDF differs from Slug by 0.964 mean 8-bit alpha levels within the tested glyph region. At extreme magnification, any finite single-channel SDF eventually exposes its bilinear sampling grid; Slug and CSAC instead continue evaluating the original font-unit curves without rebuilding scale-dependent resources.

## Decorative-outline stress result

The redistributable corpus in `test-fonts/` confirms a weakness of CSAC's fixed
4×4 grid. On the same Latin workload, Rubik Dirt expands from DejaVu Sans's 404
segments and 5.7 average cell candidates to 22,032 segments and 245.4 average
candidates, with a maximum of 1,111. CSAC GPU p50 rises from 5.645 ms to
165.754 ms. Slug also slows to 62.972 ms, but remains substantially faster.

This means the current grid reduces typical outline work but does not place a
useful upper bound on highly detailed glyphs. An adaptive subdivision or
hierarchy would be required before treating CSAC as robust for arbitrary
artistic fonts.

## Current limitations

1. The experiment focuses on glyph rendering. Its common layout layer maps Unicode characters to glyphs and advances but is not yet a full script shaper or bidi engine.
2. TrueType `glyf` lines, quadratics, holes, and compound outlines are analytic. CFF cubic input is accepted through documented eight-way quadratic subdivision, so CFF is not strictly resolution-independent.
3. Results cover one desktop OpenGL implementation. The shaders target GLSL 330 and `glow`; timer queries degrade to “unavailable” on contexts without elapsed-time query support.
4. VRAM figures are allocation accounting, because portable OpenGL does not expose authoritative per-resource physical residency.
