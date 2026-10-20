# GPU Text Rendering Lab

An experimental Rust/`glow` laboratory for comparing GPU text rendering methods from a common TTF input and identical workloads. It includes sampled coverage and distance atlases, analytic curve renderers, an atlas-free vector mesh, and scale-aware experiments.

See [RESULTS.md](RESULTS.md) for the algorithm, reproducible benchmark, quality evidence, and current trade-offs.

See [docs/summed-area-table.html](docs/summed-area-table.html) for an illustrated, interactive explanation of the summed-area filtering technique.

See [docs/approaches.html](docs/approaches.html) for a measured, interactive summary of every renderer across the complete six-font test corpus.

See [docs/scanline-strips.html](docs/scanline-strips.html) for an illustrated, interactive explanation of analytic scanline strips, including rotation and perspective considerations.

See [docs/flux-bvh.html](docs/flux-bvh.html) for a technical explanation of analytic boundary-flux coverage, stackless BVH traversal, and whole-subtree moments.

See [test-fonts/](test-fonts/) for the redistributable font corpus, including rough decorative, blackletter, script, serif, baseline sans, and complex CJK cases.

## Implemented approaches

1. `approaches/bitmap`: a conventional 48 px grayscale alpha atlas. It uses one `R8` texture and one instanced draw. It is intentionally resolution-dependent and exposes blur at large scales as a baseline.
2. `approaches/sdf`: a 96 px single-channel `R16F` atlas whose texels measure signed distance directly to the continuous TTF line/quadratic outline. It uses a 12 px band and `fwidth`-based screen-space antialiasing. This avoids the thresholded-raster grid and 8-bit distance quantization of the original baseline.
3. `approaches/slug`: a paper/reference-guided implementation of Eric Lengyel's Slug algorithm. It selects sorted curves from 16 horizontal and vertical bands, analytically integrates coverage along both pixel axes, and submits one tight instanced quad per visible glyph. The implementation credits and links the public reference shaders in its source. It is resolution-independent for TrueType quadratics; OpenType CFF cubics currently use documented quadratic subdivision.
4. `approaches/hybrid`: the new cell-seeded analytic coverage method. It adds a compact 4×4 winding/edge grid per unique glyph so interior fragments avoid curve work and boundary fragments inspect only nearby edges while retaining analytic, resolution-independent coverage.
5. `approaches/adaptive`: Slug-style analytic coverage with 16–64 bands selected per glyph axis. It keeps ordinary outlines compact while bounding the candidate loops of detailed decorative glyphs more effectively.
6. `approaches/lod`: a three-tier composition that uses adaptive original-curve coverage through 10 px, continuous SDF above 10 px through 192 px, and analytic coverage again above 192 px. It favors tiny-text appearance and extreme-scale accuracy while retaining SDF speed for ordinary text.
7. `approaches/gradient-sdf`: a new `R16F` distance plus `R8` gradient-direction atlas. Its shader reconstructs a local Taylor plane from the closest source-curve point, improving magnified curves and corners without analytic fragment loops.
8. `approaches/curvature-sdf`: an experimental second-order reconstruction using neighboring gradient directions. It is retained in the interactive comparison as a measured negative result: feature-boundary noise increases error and five direction fetches cost more than the first-order method.
9. `approaches/coverage-pyramid`: a non-distance-field 192 px `R8` alpha atlas with guarded glyphs and a complete mip pyramid. A slightly sharpened trilinear lookup preserves pre-integrated area coverage at tiny sizes with bitmap-like speed, at the cost of more VRAM and finite magnification resolution.
10. `approaches/mesh`: an atlas-free Lyon tessellation of original font outlines. Unique glyph geometry is cached and glyph order is preserved with one transformed draw per instance. A screen-space analytic fringe supplies edge coverage without depending on MSAA. It builds quickly but submits many triangles.
11. `approaches/summed-area-table`: a 192 px coverage atlas represented as an `R32F` two-dimensional prefix sum. Four texture samples recover the exact rectangular source average for each screen pixel, improving arbitrary-ratio tiny-text filtering at a substantial VRAM cost.
12. `approaches/cubic-sdf`: the same 96 px continuous-outline `R16F` distance atlas as scalar SDF, prefiltered into cubic B-spline coefficients. Edge-band pixels use four hardware-filtered reads to reconstruct a smooth 4×4 neighborhood; securely opaque or transparent fragments exit after one conservative probe. This improves all measured magnification cases without additional VRAM or a second representation.
13. `approaches/cell-axial`: a measured analytic experiment that combines CSAC's cell-local curve lists with horizontal and vertical pixel-coverage integrals. It preserves original curves and builds compactly, but the added integration work makes it slower than both CSAC and Slug on the dense benchmark.
14. `approaches/implicit-quadratic`: an atlas-free chord-fill mesh with sparse implicit Bézier correction triangles and analytic line fringes. It builds in roughly a millisecond, uses modest geometry memory, and avoids per-fragment curve searches. It is especially strong on straight magnified edges and competitive at tiny sizes, though curved magnified edges and high draw count remain weaknesses.
15. `approaches/sdf-sat`: one spatially packed `R32F` atlas containing a continuous SDF on the left and its coverage prefix table on the right. A coherent footprint branch uses one SDF lookup for magnification or four SAT lookups for minification, with a narrow transition near native sampling.
16. `approaches/packed-sdf-sat`: an `RGB16F` storage experiment containing half-float SDF plus high/low split normalized SAT values. It preserves combined-atlas quality and reduces accounted memory by 22%, but more than doubles ordinary GPU time on the tested hardware.
17. `approaches/direct-outline`: a one-draw atlas-free experiment that stores original TTF segments and evaluates winding plus closest distance in each glyph-quad fragment. It is the most accurate non-mesh result measured so far and builds in under a millisecond, but its brute-force fragment loop is too slow for dense text.
18. `approaches/outline-bvh`: a stackless bounding-volume hierarchy over direct-outline segments. It preserves direct rendering bit-for-bit, but divergent traversal and extra node fetches make it slower even for the 22,032-segment rough-font workload; it is retained as a negative result.
19. `approaches/scanline-strips`: splits outlines into vertically monotone curve pairs and stores the resulting analytic interior strips. Its transform-capable renderer submits one bounding quad per glyph and tests a 4×4 screen-space footprint against the original curve boundaries. It supports the shared model/view/projection pipeline and is exposed in the GUI as the leading all-scale vector candidate.
20. `approaches/strip-cells`: a random-access program experiment over the same analytic strips. One glyph quad selects an 8×8 cell-local strip list, fixing per-strip overlap compositing and reducing the ordinary workload to one draw and 15,680 triangles. Indirection, repeated indices, and divergent fragment loops make it slower and larger than geometry-driven strips, so it is retained as a measured negative result.
21. `approaches/implicit-quadrature`: evaluates the sparse implicit curve-correction shader at a 4×4 subpixel quadrature. Concentrating extra arithmetic on boundaries costs essentially nothing on the dense benchmark, but does not improve the independent-reference error because chord coverage and multi-pass correction composition dominate. It is retained as a negative result.
22. `approaches/scale-cache`: a scale-keyed raster cache that regenerates glyph bitmaps for the requested size instead of stretching one fixed-resolution atlas. It provides a practical sampled baseline for changing text scale at the cost of additional cache memory and regeneration work.
23. `approaches/reference`: a deliberately slow ground-truth renderer that evaluates the original line and quadratic outlines at an 8×8 screen-space subpixel grid. It uses the same glyph transforms, camera, depth testing, and blending contract as every production candidate, so it remains valid for rotation and perspective as well as axis-aligned text.
24. `approaches/exact-strips`: resolves the fill into non-overlapping curved trapezoids, then analytically integrates their box-filtered area. It handles arbitrary affine pixel parallelograms by splitting at curve/footprint-edge intersections and evaluating closed-form `x dy` contour integrals; perspective currently uses a 4×4 screen-space fallback.
25. `approaches/analytic-haar`: stores analytically integrated interior energy in a sparse Haar quadtree refined to at most a 256×256 grid. Only boundary-crossing cells allocate descendants; the shader selects and blends dyadic levels from screen-space derivatives. It trades more texture indirection for substantially less storage than a dense SAT.
26. `approaches/area-quadtree`: traverses the sparse analytic energy tree directly against each pixel footprint. Contained cells contribute their stored area without descent, while only intersected boundary cells refine; this is much more accurate than image reconstruction but turns minification into a variable-length tree query.
27. `approaches/moment-area-tree`: augments each analytic area-tree cell with its exact covered centroid. Cutoff cells reconstruct a linear density matching area and first moments, then integrate that residual over the pixel intersection; this preserves more boundary placement information than a uniform cell average without evaluating curves in the fragment shader.
28. `approaches/moment-grid`: packs exact area and centroid into a 64×64 `RGB8` texture-array layer per glyph and aggregates both through a mip hierarchy. A derivative-selected level integrates no more than 25 linear cell residuals, replacing tree traversal with fixed outline-independent work.
29. `approaches/moment-edge-grid`: uses the moment grid's centroid direction as a local edge normal and inverts the projected-square area CDF to place an exact-area half-plane. It tests sharp BREP-like surface reconstruction against smooth volumetric density using identical compact input data.
30. `approaches/second-moment-grid`: adds exact normalized radial spread to every moment cell. A quadratic density matches area, centroid, and this second moment while retaining closed-form rectangular integration and bounded 5×5 shader work.
31. `approaches/full-moment-grid`: stores the complete symmetric second-moment tensor in a second `RGB8` grid. A general anisotropic quadratic density matches area, centroid, axial spread, and cross-covariance with the same bounded query.
32. `approaches/interval-strips`: accelerates exact original-curve strip integration with conservative derivative-selected y-interval bins. Each pixel evaluates only locally overlapping strips without sacrificing affine or perspective support.
33. `approaches/packed-moment-grid`: packs all six full-moment channels into one `RGB16UI` texel. It preserves the anisotropic quadratic reconstruction while replacing two texture fetches with one fetch and integer unpacking.
34. `approaches/cubic-moment-grid`: stores all ten exact area moments through degree three. A complete cubic Legendre density remains closed-form integrable over the pixel footprint while retaining fixed 5×5 work.
35. `approaches/spectral-glyph`: stores a compact half-plane of complex Fourier area coefficients per glyph. Derivative-aware sinc filtering reconstructs average pixel energy directly for affine pixel footprints without a spatial atlas.
36. `approaches/low-rank-integral`: factorizes exact 64×64 coverage into eight separable components whose one-dimensional prefixes integrate pixel boxes with eight packed texture reads.
37. `approaches/half-low-rank-integral`: stores the same rank-eight prefix factors in `RGBA16F`, testing a 2,080-byte-per-glyph representation against prefix-subtraction precision loss.
38. `approaches/curve-residual-tree`: combines sparse exact-area quadtree nodes with original scanline-strip residuals at boundary leaves. Large footprints consume stored energy quickly, while magnified boundary pixels fall through to exact curve integration instead of exposing a finite grid.
39. `approaches/legendre-glyph`: integrates original line and quadratic outlines directly into 171 shifted-Legendre modes using Green's theorem. Fifty packed `RGBA16F` texels per glyph let the shader integrate the represented polynomial analytically over each derivative-derived pixel box, providing fixed-cost scale-aware filtering without a spatial atlas.
40. `approaches/spline-area-tree`: reconstructs exact sparse dyadic cell averages with compact linear B-splines and analytically integrates their tent support over each pixel box. It tests a localized continuous energy basis without combining rendering techniques.
41. `approaches/msdf`: stores exact line/quadratic edge distances in an edge-coloured `RGB8` atlas. Median reconstruction preserves sharp corners that a scalar field rounds; dense outlines conservatively use all-channel scalar encoding when three independent edge colours are insufficient.
42. `approaches/signed-displacement-field`: stores closest-outline displacement and signed distance in packed `RGB10`. The displacement supplies a boundary normal whose covariant Jacobian transform yields locally screen-correct antialiasing under rotation, anisotropic scaling, and perspective.
43. `approaches/covariant-sdf`: pairs stable bilinear `R16F` signed distance with a nearest-sampled analytic `R8` normal. Covariant normal transformation provides accurate screen-space antialiasing under affine and perspective transforms without interpolating full closest-point vectors.
44. `approaches/unit-normal-sdf`: packs signed-distance unit normal and signed distance into one `RGB8` texel. One filtered lookup supplies a covariant local edge model, retaining most covariant-SDF quality at near-scalar rendering cost.
45. `approaches/ewa-coverage`: filters a 192 px coverage mip pyramid using a derivative-derived ellipse. Minor-axis LOD plus eight bounded major-axis samples targets average pixel energy under rotated, anisotropic, and perspective minification.
46. `approaches/affine-coverage`: maps the derivative-derived screen pixel to its exact atlas-space parallelogram and applies fixed 4x4 midpoint quadrature. A sub-footprint mip level bounds aliasing while retaining rotation, shear, anisotropic scale, and perspective behaviour.
47. `approaches/triangle-area`: tessellates glyph interiors into non-overlapping triangles and stores them in a stackless area BVH. Fragments consume fully enclosed nodes by stored area and analytically clip only boundary triangles against the local pixel parallelogram.
48. `approaches/edge-flux`: maps original directed edges into the unit pixel and uses Green's theorem to integrate clamped quadratic boundary flux in closed form. It is compact, transform-covariant, accurate across the test corpus, and faster than exact strips on tested dense text.
49. `approaches/polygon-flux`: resolves the nonzero fill through tessellation, discards shared interior edges, and applies the same analytic flux integral only to the polygon-union boundary. It validates topology resolution without retaining interior geometry, at higher ordinary-font shader cost.
50. `approaches/half-edge-flux`: stores the original edge-flux control points in `RGBA16F`. It halves segment-texture storage while retaining the same closed-form shader and nearly the same measured coverage.
51. `approaches/packed-edge-flux`: packs six glyph-relative 10-bit control-point coordinates and a curve flag into one `RG32UI` texel per edge. It quarters original segment storage at the cost of decode work and visible quantization under extreme enlargement.
52. `approaches/flux-bvh`: bounds original edges in a stackless hierarchy, rejects nodes outside the transformed pixel, and consumes accepted subtrees through endpoint deltas or exact boundary moments. It preserves exact flux while accelerating very dense outlines.
53. `approaches/compact-flux-bvh`: keeps flux geometry and moments at full precision while storing inflated conservative node bounds in `RGBA16F`. It reduces hierarchy VRAM without changing coverage, at some traversal/fetch cost.
54. `approaches/event-flux`: computes original-curve pixel area by intersecting quadratic parameter intervals instead of sorting crossings. Exact local polynomial integration avoids large antiderivative cancellation; lines use a separate clipped-ramp integral. It retains ordinary glyph quads and original full-precision outlines without a hierarchy.
55. `approaches/bilinear-area`: integrates a finite coverage pyramid over the oriented pixel parallelogram using analytic polygon moments. This separates integration error from representation error: it integrates the bilinear field accurately, but source rasterization and mip filtering still soften edges.

The comparison shell loads one TTF face, lays out realistic text, initializes a `glow` OpenGL context, and submits the same scene to every renderer through `GlyphScene`. Each glyph carries its ID, full 4×4 model transform, premultiplied-compatible RGBA colour, and ordering. A shared `RenderFrame` supplies the camera view/projection matrices and viewport. Techniques own font resources, geometry, shaders, and draw submission; the bench owns layout, scene animation, the framebuffer, depth testing, and common blending.

## Run

```sh
cargo run --release -p text-render-lab
cargo run --release -p text-render-lab -- --font /path/to/font.ttf
cargo run --release -p text-render-lab --bin benchmark
cargo run --release -p text-render-lab --bin benchmark -- --size-ladder
cargo run --release -p text-render-lab --bin benchmark -- --tiny
cargo run --release -p text-render-lab --bin benchmark -- test-fonts/RubikDirt-Regular.ttf
cargo run --release -p text-render-lab --bin benchmark -- 'test-fonts/DancingScript[wght].ttf'
cargo run --release -p text-render-lab --bin benchmark -- test-fonts/DejaVuSans.ttf --tiny --only event-flux,bilinear-area,edge-flux,slug
cargo run --release -p text-render-lab --bin benchmark -- test-fonts/ipag.ttf --cjk --only event-flux,bilinear-area,edge-flux,flux-bvh,slug
```

The default font search covers common Linux, macOS, and Windows locations.

## Shader sources

GLSL stages live under the owning crate's `shaders/` directory and are embedded
at compile time with `include_str!`; release binaries therefore have no runtime
dependency on the source tree. The shared `crates/gl-shader` helper reports the
program, stage, source path, compiler log, and numbered assembled source when a
shader fails. Renderer variants retain complete default files on disk and add
their small `#define` sets immediately after the version directive at startup.

The application shows any selected approaches side-by-side in horizontally scrollable, fixed-width columns, with an independently scrollable control sidebar. SDF and scanline strips start enabled; every distinct implemented technique is available in the sidebar under the exact name of its `approaches/` directory. Technique resources are built lazily the first time a technique becomes visible and remain cached while it is hidden. Dropping a new `.ttf` invalidates the old caches and immediately rebuilds only the currently visible techniques. Bench controls independently select content (a printable ASCII table, several pages from Project Gutenberg’s public-domain *Moby-Dick*, or an 8–80 px size comparison), view (front-facing or camera-projected perspective), and modifiers (per-glyph rotation, colour, animation, overlap, and opaque-scene occlusion). Long text wraps at word boundaries, fits the page width, and continues below the viewport for panning; an over-wide individual word falls back to character wrapping. The text-scale control uniformly scales the completed layout in scene space without reshaping or reflowing it. Dragging any render viewport pans the shared comparison camera, while the mouse wheel zooms all viewports together around the pointer; “Reset viewport” restores the default camera. CPU submission and GPU timings update continuously and show a rolling one-second average. Each column keeps its technique summary, font preparation, scene upload, timing, draw count, triangle count, and VRAM statistics at the bottom.

## Measurement contract

Every approach receives the same already-positioned glyph stream and camera. The single-sample transparent text pass uses depth testing against opaque scene objects, premultiplied-alpha blending, and no MSAA dependency. It explicitly accounts for allocated GPU buffers and textures and reports font preparation, scene upload, CPU submission, non-blocking asynchronous GPU timer-query duration, glyph count, draw calls, and triangles. Source TTF bytes are tracked separately from VRAM.

## Automated rendering validation

The focused area experiment suite compares all six representative font glyphs
against an independent f64 nonzero-winding CPU sampler. It checks subpixel
phases, minification, magnified edge crops, rotation, shear, reflection, and a
true projective camera. CPU sampling increases when 32×32 and 64×64 disagree;
the hardest current cases need 512×512. Perspective is independently checked
by inverse-mapping screen subpixels. Atlas growth also verifies newly prepared
glyphs through the GUI's dynamic renderer interface.
Optional image output contains the CPU reference, Edge Flux, Event Flux, and
bilinear-area results from left to right:

```sh
cargo test --release -p text-render-lab --test area_experiments -- --nocapture
TEXT_RENDER_AREA_IMAGES=/tmp/text-area-images cargo test --release -p text-render-lab --test area_experiments -- --nocapture
# Mesa-specific check that newer OpenGL/GLSL features are not required:
MESA_GL_VERSION_OVERRIDE=3.3 MESA_GLSL_VERSION_OVERRIDE=330 cargo test --release -p text-render-lab --test area_experiments
```

These tests and benchmarks create off-screen pbuffers and no visible windows.
OpenGL 3.3 compatibility is the implementation baseline; measured desktop GPU
timings do not establish performance or driver compatibility on phones.

`cargo test --workspace` creates a single-sample, windowless OpenGL pbuffer, renders every approach off-screen, reads the framebuffer back, and checks visible coverage, opaque interiors, antialiased edges, plausible cross-renderer coverage, and preservation of counters/holes. It also sends every GUI renderer a shared perspective scene with depth testing, full per-glyph transforms, and alternating glyph colours. It does not open or move desktop windows.

Quality is measured against the `reference` approach, using both mean and
maximum alpha error in cropped glyph regions. The CLI benchmark also reports
glyph-region alpha MAE against that renderer. An independent Fontdue 32× CPU
rasterization cross-checks the GPU oracle, while a 16×/32× convergence test
guards the CPU check. The regression corpus covers sans, serif italic, script,
blackletter, rough decorative, and CJK TTFs.
