# GPU Text Rendering Lab

An experimental Rust/`glow` laboratory for comparing GPU text rendering methods from a common TTF input and identical workloads. It includes sampled coverage and distance atlases, analytic curve renderers, an atlas-free vector mesh, and scale-aware experiments.

See [RESULTS.md](RESULTS.md) for the algorithm, reproducible benchmark, quality evidence, and current trade-offs.

See [docs/summed-area-table.html](docs/summed-area-table.html) for an illustrated, interactive explanation of the summed-area filtering technique.

See [docs/scanline-strips.html](docs/scanline-strips.html) for an illustrated, interactive explanation of analytic scanline strips, including rotation and perspective considerations.

See [test-fonts/](test-fonts/) for the redistributable font corpus, including rough decorative, blackletter, script, serif, baseline sans, and complex CJK cases.

## Implemented approaches

1. `approaches/bitmap`: a conventional 48 px grayscale alpha atlas. It uses one `R8` texture, a compact 32-byte instance per visible glyph, and one instanced draw. It is intentionally resolution-dependent and exposes blur at large scales as a baseline.
2. `approaches/sdf`: a 96 px single-channel `R16F` atlas whose texels measure signed distance directly to the continuous TTF line/quadratic outline. It uses a 12 px band and `fwidth`-based screen-space antialiasing. This avoids the thresholded-raster grid and 8-bit distance quantization of the original baseline.
3. `approaches/slug`: a paper/reference-guided implementation of Eric Lengyel's Slug algorithm. It selects sorted curves from 16 horizontal and vertical bands, analytically integrates coverage along both pixel axes, and submits one tight instanced quad per visible glyph. The implementation credits and links the public reference shaders in its source. It is resolution-independent for TrueType quadratics; OpenType CFF cubics currently use documented quadratic subdivision.
4. `approaches/hybrid`: the new cell-seeded analytic coverage method. It adds a compact 4×4 winding/edge grid per unique glyph so interior fragments avoid curve work and boundary fragments inspect only nearby edges while retaining analytic, resolution-independent coverage.
5. `approaches/adaptive`: Slug-style analytic coverage with 16–64 bands selected per glyph axis. It keeps ordinary outlines compact while bounding the candidate loops of detailed decorative glyphs more effectively.
6. `approaches/lod`: a three-tier composition that uses adaptive original-curve coverage through 10 px, continuous SDF above 10 px through 192 px, and analytic coverage again above 192 px. It favors tiny-text appearance and extreme-scale accuracy while retaining SDF speed for ordinary text.
7. `approaches/gradient-sdf`: a new `R16F` distance plus `R8` gradient-direction atlas. Its shader reconstructs a local Taylor plane from the closest source-curve point, improving magnified curves and corners without analytic fragment loops.
8. `approaches/curvature-sdf`: an experimental second-order reconstruction using neighboring gradient directions. It is retained as a measured negative result rather than exposed in the interactive comparison: feature-boundary noise increases error and five direction fetches cost more than the first-order method.
9. `approaches/coverage-pyramid`: a non-distance-field 192 px `R8` alpha atlas with guarded glyphs and a complete mip pyramid. A slightly sharpened trilinear lookup preserves pre-integrated area coverage at tiny sizes with bitmap-like speed, at the cost of more VRAM and finite magnification resolution.
10. `approaches/mesh`: an atlas-free Lyon tessellation of original font outlines. Unique glyph geometry is cached, repeated glyphs use compact transforms, and each unique glyph is submitted as an instanced indexed draw. Eight-sample hardware coverage handles tiny text; above 10 px, cached normal/alpha boundary strips smoothly expand to a 0.75 px analytic fringe. It builds quickly but submits many triangles.
11. `approaches/summed-area-table`: a 192 px coverage atlas represented as an `R32F` two-dimensional prefix sum. Four texture samples recover the exact rectangular source average for each screen pixel, improving arbitrary-ratio tiny-text filtering at a substantial VRAM cost.
12. `approaches/cubic-sdf`: the same 96 px continuous-outline `R16F` distance atlas as scalar SDF, prefiltered into cubic B-spline coefficients. Edge-band pixels use four hardware-filtered reads to reconstruct a smooth 4×4 neighborhood; securely opaque or transparent fragments exit after one conservative probe. This improves all measured magnification cases without additional VRAM or a second representation.
13. `approaches/cell-axial`: a measured analytic experiment that combines CSAC's cell-local curve lists with horizontal and vertical pixel-coverage integrals. It preserves original curves and builds compactly, but the added integration work makes it slower than both CSAC and Slug on the dense benchmark.
14. `approaches/implicit-quadratic`: an atlas-free chord-fill mesh with sparse implicit Bézier correction triangles and analytic line fringes. It builds in roughly a millisecond, uses modest geometry memory, and avoids per-fragment curve searches. It is especially strong on straight magnified edges and competitive at tiny sizes, though curved magnified edges and high draw count remain weaknesses.
15. `approaches/sdf-sat`: one spatially packed `R32F` atlas containing a continuous SDF on the left and its coverage prefix table on the right. A coherent footprint branch uses one SDF lookup for magnification or four SAT lookups for minification, with a narrow transition near native sampling.
16. `approaches/packed-sdf-sat`: an `RGB16F` storage experiment containing half-float SDF plus high/low split normalized SAT values. It preserves combined-atlas quality and reduces accounted memory by 22%, but more than doubles ordinary GPU time on the tested hardware.
17. `approaches/direct-outline`: a one-draw atlas-free experiment that stores original TTF segments and evaluates winding plus closest distance in each glyph-quad fragment. It is the most accurate non-mesh result measured so far and builds in under a millisecond, but its brute-force fragment loop is too slow for dense text.
18. `approaches/outline-bvh`: a stackless bounding-volume hierarchy over direct-outline segments. It preserves direct rendering bit-for-bit, but divergent traversal and extra node fetches make it slower even for the 22,032-segment rough-font workload; it is retained as a negative result.
19. `approaches/scanline-strips`: splits outlines into vertically monotone curve pairs and renders analytic interior strips. Exact vertical clipping plus two-point Gaussian integration gives the best measured tiny and magnified quality, while merged strips use far fewer triangles than tessellated meshes. It is exposed in the GUI as the leading all-scale vector candidate.
20. `approaches/strip-cells`: a random-access program experiment over the same analytic strips. One glyph quad selects an 8×8 cell-local strip list, fixing per-strip overlap compositing and reducing the ordinary workload to one draw and 15,680 triangles. Indirection, repeated indices, and divergent fragment loops make it slower and larger than geometry-driven strips, so it is retained as a measured negative result.
21. `approaches/implicit-quadrature`: evaluates the sparse implicit curve-correction shader at a 4×4 subpixel quadrature. Concentrating extra arithmetic on boundaries costs essentially nothing on the dense benchmark, but does not improve the independent-reference error because chord coverage and multi-pass correction composition dominate. It is retained as a negative result.
22. `approaches/projective-strips`: the transformed-text extension of scanline strips. It follows a conventional 3D renderer layout—one instanced bounding-box quad per glyph, model/view/projection matrices, and perspective-correct glyph coordinates—then evaluates a 4×4 screen-space footprint against the glyph's analytic strips in one draw.

The comparison shell loads a TTF, builds deterministic size-ladder and large Lorem Ipsum workloads, initializes a `glow` OpenGL context, and reports the GL implementation plus common input metrics.

## Run

```sh
cargo run --release -p text-render-lab
cargo run --release -p text-render-lab -- --font /path/to/font.ttf
cargo run --release -p text-render-lab --bin benchmark
cargo run --release -p text-render-lab --bin benchmark -- --size-ladder
cargo run --release -p text-render-lab --bin benchmark -- --tiny
cargo run --release -p text-render-lab --bin benchmark -- test-fonts/RubikDirt-Regular.ttf
cargo run --release -p text-render-lab --bin benchmark -- 'test-fonts/DancingScript[wght].ttf'
```

The default font search covers common Linux, macOS, and Windows locations.

The application shows enabled approaches side-by-side. Bitmap and SDF start enabled; the more expensive analytic renderers are opt-in. Controls include the size ladder, large Lorem workload, 2D rotation, and a camera-projected 3D text plane. Selecting either transformed case isolates the projective-strip renderer. The complete workload scales from 0.25× through 4×. Drop a `.ttf` file onto the window to rebuild every renderer from that font.

## Measurement contract

Every approach receives the same positioned glyph stream. It explicitly accounts for allocated GPU buffers and textures and reports CPU submission time, non-blocking asynchronous GPU timer-query duration, glyph count, draw calls, and triangles. Source TTF bytes are tracked separately from VRAM.

## Automated rendering validation

`cargo test --workspace` creates a windowless OpenGL pbuffer, renders every approach off-screen, reads the framebuffer back, and checks visible coverage, opaque interiors, antialiased edges, plausible cross-renderer coverage, and preservation of counters/holes. It does not open or move desktop windows.

Quality is measured in cropped glyph regions with both mean and maximum alpha
error against an independent CPU reference: Fontdue rasterizes the original
TTF outline at 32× linear resolution and the test box-integrates it back to the
target pixel grid. A 16×/32× convergence test guards the oracle. The regression
corpus covers sans, serif italic, script, blackletter, rough decorative, and CJK TTFs.
