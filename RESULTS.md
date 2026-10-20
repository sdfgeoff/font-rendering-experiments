# GPU text rendering results

Measurements below are dated snapshots on one GPU, not universal performance claims.

## Event flux and bilinear area experiments (2026-10-21)

Two new selectable approaches test different ways of calculating pixel energy.
Both use GLSL 330, ordinary textures and instanced glyph quads, with no compute,
storage buffers, subgroup operations or MSAA. The existing approaches remain
available as baselines.

1. **Event-integrated flux** keeps the original full-precision outline, but
   intersects quadratic parameter intervals directly instead of sorting up to
   ten curve/pixel crossing events. Each interval uses an exact local cubic
   integral. A separate line kernel integrates a clipped ramp. This removes
   sorting and avoids subtracting large, nearly equal quartic antiderivatives.
   It has no BVH and still visits every original edge.
2. **Bilinear area integration** treats a coverage texture as a continuous
   density field. It clips the oriented pixel parallelogram against bilinear
   cells and integrates their area, first moments and mixed moment exactly.
   This is exact for the represented field, not the original glyph: the 192 px
   source raster, mip prefilter and bilinear reconstruction remain lossy.

### Matched throughput measurements

Release build, AMD Radeon Graphics (Renoir, radeonsi/ACO), Mesa 26.2.4,
OpenGL 4.6 core; shaders target 3.3. Each renderer gets 8 warmup and 40 measured
frames in a 1440×900 single-sample pbuffer. Renderers and benchmark processes
run serially. Entries are **GPU p50 / p95 milliseconds**, not single-frame
measurements. Build time is excluded. These are desktop measurements; they do
not establish performance on a phone.

| Workload | Glyphs | Event flux | Edge flux | Flux BVH | Slug | Bilinear area |
|---|---:|---:|---:|---:|---:|---:|
| DejaVu Sans, 8 px | 9,247 | 2.831 / 2.850 | 5.508 / 5.527 | 8.126 / 8.150 | 0.899 / 0.906 | 2.311 / 2.483 |
| DejaVu Sans, 16 px | 9,213 | 4.298 / 4.917 | 8.447 / 8.482 | 11.695 / 11.731 | 1.579 / 1.592 | 7.210 / 7.306 |
| DejaVu Sans, size ladder | 428 | 1.099 / 1.101 | 1.900 / 1.912 | 2.158 / 2.181 | 0.625 / 0.626 | 1.030 / 1.032 |
| Rubik Dirt, 8 px | 9,246 | 69.805 / 70.112 | 141.051 / 141.644 | 58.105 / 58.390 | 17.134 / 17.468 | 2.583 / 2.672 |
| IPA Gothic, Japanese 8 px | 5,720 | 4.324 / 4.340 | 9.579 / 9.616 | 13.781 / 13.830 | 1.655 / 1.673 | 2.693 / 2.699 |

Event flux is 1.7–2.2× faster than direct Edge Flux in these workloads with
identical accounted storage (747.6 KiB for dense DejaVu, including instances).
A separate 40-frame DejaVu 8 px run measured 2.844 / 2.921 ms versus Edge Flux's
5.487 / 5.521 ms. Slug remains faster; Rubik Dirt still favors the BVH over
direct event integration. Removing traversal is therefore not a universal
answer to complex outlines.

Bilinear area uses the coverage pyramid's storage (2,100.3 KiB for dense
DejaVu), but is slower and softer than that baseline. In the matched 8 px run,
the pyramid takes 0.062 ms and affine coverage quadrature takes 0.334 ms versus
bilinear integration's 2.311 ms. At 16 px those values are 0.084, 0.482 and
7.210 ms. Exact integration does not recover information lost by prefiltering;
this experiment is retained as a measured negative result, not a new default.

### Accuracy and limitations

The focused `area_experiments` integration test compares the new shaders with
an independent f64 CPU nonzero-fill oracle, not just the GUI's 8×8 GPU
reference. Rational-quadratic scanline crossings count the same sample centres
as a dense screen-space sample grid. It starts at 32×32 versus 64×64 and raises
resolution through 1024×1024 when the convergence check requires it. A separate
inverse-homography point sampler cross-checks the perspective oracle; known
rectangle, hole and overlapping-contour cases validate its fill rule.
Every reference-convergence stage uses the same 0.75 edge-MAE / 3 maximum
alpha-unit tolerance. Here edge MAE averages pixels where either image is
partially covered or the images differ. That pairwise mask can grow for a
blurrier result, so these values are not an identical-mask ranking; maximum
pixel error and total alpha energy are reported separately.

The corpus uses actual sans, italic, script, rough decorative, blackletter and
Japanese glyphs. Cases include 1–48 px, cropped 384/768 px magnification,
subpixel phases, rotation, shear, reflection and a perspective camera. Atlas
growth checks call the same dynamic `Renderer::prepare` path used by the GUI,
verify newly introduced glyphs, and check transparent support for leakage.
Image strips can be saved with `TEXT_RENDER_AREA_IMAGES=/tmp/text-area-images`.

All **73 cases** pass on the normal context and with Mesa explicitly limited to
OpenGL 3.3 / GLSL 330. Event flux's mean of per-case edge MAE is **0.124 / 255**,
worst case edge MAE **0.667 / 255**, and maximum single-pixel error **2 / 255**.
The hardest reference cases require 512×512 samples. Local integration also
removes large baseline cancellation artifacts: the IPA Gothic 768 px crop
changes from 168.42 edge MAE / 255 maximum to 0.041 / 1; the italic 384 px crop
reduces maximum error from 46 to 1. These are measured cases, not a universal
floating-point error bound.

Bilinear area's mean case edge MAE is 19.492, worst 44.914 and maximum pixel
error 218, on the same 0–255 scale. Every uncropped affine case preserves total
alpha energy within the test's 3% plus four quantization-unit allowance,
including 1 px and 2 px glyphs. This illustrates why energy alone is not enough:
a blurry renderer can preserve total ink while placing it in the wrong pixels.
Atlas growth leaves Event Flux bit-identical, but changes Bilinear's same-glyph
maximum alpha by 9 at 8 px and 31 under rotation because of shared mip phase;
the corresponding energy changes are only −0.040% and +0.015%.

All 93 workspace library/binary unit tests and the three-test full off-screen
suite also pass, including shared scene contracts for all 55 renderers. The
release GUI is built without opening a window.

Event flux still integrates signed winding, not the Boolean union of arbitrary
overlapping same-direction contours. Exactness applies to original lines and
quadratics under affine transforms; perspective uses a locally affine pixel
footprint, and CFF cubics retain the shared loader's eight-quadratic
approximation. The tests do not establish arbitrary-font or extreme-perspective
exactness. Bilinear integration caps shared mips at level four to keep their
support inside the transparent glyph guard; atlas repacking can change mip
phase even without bleeding.

The [HTML catalogue](docs/approaches.html) has measurements for both new methods
on all six fonts. Its 8×8 reference is deliberately retained for historical
comparability, so its error values include reference sampling error and must
not be mistaken for the converged-CPU results. Historical rows were not all
recaptured on the current driver; use the matched table above for these speed
comparisons.

```sh
cargo test -p direct-outline-renderer -p bilinear-area-renderer --lib
cargo test -p text-render-lab --test area_experiments -- --nocapture
cargo run --release -p text-render-lab --bin benchmark -- test-fonts/DejaVuSans.ttf --tiny --only event-flux,bilinear-area,edge-flux,flux-bvh,slug,affine-coverage,coverage-pyramid
cargo run --release -p text-render-lab --bin benchmark -- test-fonts/ipag.ttf --cjk --only event-flux,bilinear-area,edge-flux,flux-bvh,slug
```

## Curved trapezoid and direct scanline comparison (2026-08-12)

The proposed curved-trapezoid and analytic scanline formulations were already
represented by two existing approaches. `exact-strips` resolves the nonzero
fill during preprocessing into non-overlapping curved trapezoids, pairs the
ordered scanline crossings, and integrates each clipped span in closed form.
If the crossings are not paired into spans, their signed clamped `x dy` sum is
Green-theorem boundary flux: the existing `edge-flux` formulation. A second
direct scanline renderer would therefore duplicate Edge Flux, while another
prepaired scanline renderer would duplicate exact strips.

Fresh tiny-Lorem runs used 8 warmup frames and 40 measured frames per renderer
in the same off-screen OpenGL pbuffer context. The interval variant changes
only candidate selection; it produces the same curved-trapezoid coverage.

| Font | Edge Flux | Flux BVH | Curved trapezoids | Indexed trapezoids |
|---|---:|---:|---:|---:|
| DejaVu Sans | **5.541 ms** | 8.185 ms | 7.610 ms | 5.955 ms |
| DejaVu Serif Italic | **6.654 ms** | 9.921 ms | 8.804 ms | 7.028 ms |
| Dancing Script | **9.105 ms** | 12.196 ms | 16.283 ms | 13.611 ms |
| UnifrakturCook | **5.752 ms** | 8.419 ms | 8.023 ms | 6.218 ms |
| Rubik Dirt | 143.543 ms | **58.924 ms** | 216.151 ms | 155.580 ms |
| IPA Gothic | **3.443 ms** | 5.408 ms | 4.662 ms | 3.824 ms |

The p95 values stayed within 0.006–1.177 ms of p50, so the ordering is not a
single-frame scheduling accident. Direct boundary flux wins the five ordinary,
script, blackletter, and IPA Gothic Latin workloads because it retains fewer primitives and
does no hierarchy traversal. Curved trapezoids become competitive after local
interval rejection, but resolving the interior can create more spans than the
source outline has curves. Rubik Dirt is the reversal: its extreme outline
complexity makes the BVH's 58.924 ms substantially better than direct Flux's
143.543 ms or indexed trapezoids' 155.580 ms, at the cost of 2,815.0 KiB versus
1,439.0 KiB for direct Flux.

The IPA Gothic row above uses Latin Lorem Ipsum, not Japanese glyphs. Use the
new `--cjk` benchmark workload with `test-fonts/ipag.ttf` to measure Japanese
text throughput; representative `語` accuracy is tested separately.

The full off-screen suite passed after this comparison, including shared
rotation, perspective, depth, overlap, colour, complex-font, and reference
contracts. Curved-trapezoid coverage is closed-form for axis-aligned and affine
footprints; its current perspective path remains the documented 4×4 fallback.

The tables below predate the 2026-08-06 outline reference renderer and retain
their original CPU-reference measurements. The current benchmark adds
glyph-region alpha MAE against the shared, transform-capable 8×8 outline
reference; rerun the commands below for current comparable quality values.

The 2026-08-06 exact-strip experiment analytically integrates affine quadratic
strip area instead of testing a 4×4 sample grid. On the same release
benchmark executable it renders the 8 px workload in 7.663 ms and the 16 px
workload in 8.702 ms, versus sampled strips at 15.485 ms and 24.965 ms. Both use
767.0 KiB, one draw, and 15,680 triangles. Focused CPU-outline tests reduce
cropped MAE by more than 3× across sans, script, decorative, and CJK cases.
For a rotated 48 px glyph, it measures 0.208/1 edge MAE/maximum against CPU32,
versus 5.024/22 for sampled strips. Separate box and transformed shader variants
keep the axis-aligned fast path compact; construction costs about 6.2 ms.

The 2026-08-06 analytic-Haar experiment stores exact contour-integrated cell
energy in 33,720 sparse boundary nodes. At 8 px, trilinear tree reconstruction
costs 0.404 ms and 1,279.0 KiB with 15.268 reference MAE, versus the dense SAT's
0.129 ms, 4,963.5 KiB, and 14.296 MAE. Across the six-font tiny corpus its
aggregate MAE/max is 23.574/285, improving the coverage pyramid's 26.920/289.
Direct footprint traversal over the same coefficients reaches 8.156 MAE at
8 px—better than the SAT's 14.296—while retaining 1,279.0 KiB storage and
costing 1.360 ms. On the normal 9,213-glyph workload it reaches 6.797 MAE in
2.947 ms, versus Haar at 13.036/0.909 ms and SAT at 10.729/0.188 ms. The
six-font tiny corpus is less favorable: 13.161 aggregate MAE versus SAT's
7.431. The two tree query modes remain separate GUI approaches because they
expose a clear quality/throughput choice rather than a universal ordering.
Adding exact first moments to cutoff cells lowers the same 8 px DejaVu error
again, from 8.156 to 6.029 MAE. The moment tree costs 2.289 ms and 1,823.0 KiB:
26% lower error for 41% more GPU time and 39% more storage than uniform-residual
traversal. Across the six-font tiny corpus it scores 7.595/82 aggregate
MAE/maximum, essentially matching SAT's 7.431/76 while using 61% less memory.
On the normal workload it reaches 5.297 MAE in 5.283 ms, versus exact strips at
5.825/8.734 ms and combined SDF+SAT at 6.376/0.216 ms.
A fixed 64×64 moment grid removes traversal: at 8 px, a bounded 5×5 query scores
6.472 MAE in 0.503 ms with 1,119.0 KiB. Its six-font tiny aggregate is
7.904/89, close to both the moment tree's 7.595/82 and SAT's 7.431/76. On the
normal workload it reaches 5.798 MAE in 0.954 ms, essentially matching exact
strips' 5.825 at about one ninth of the GPU time.
At 192–768 px, its 8.983–16.902 edge MAE beats scalar SDF in all six focused
cases but increasingly trails original-curve strips, exposing the finite base
grid as a gradual curvature loss rather than a hard pixelation threshold.
Reinterpreting the same moments as area-matched half-planes improves the 8 px
result to 6.071 MAE in 1.025 ms and the normal result to 5.202 in 1.896 ms. Its
six-font aggregate is 8.137/82. The sharper surface model helps both 192 px
glyphs, but a single plane fails on corners at extreme zoom: 768 px `A` edge
MAE is 29.944 versus the linear grid's 16.902.
Adding exact radial second moments instead produces a quadratic volumetric
reconstruction. It improves the 8 px result from 6.472 to 6.271 MAE and the
normal result from 5.798 to 5.527, while GPU time rises from 0.495 to 0.612 ms
at 8 px and from 0.952 to 1.186 ms normally. `RGBA8` storage is 1,247.0 KiB,
128 KiB above the linear grid. Its six-font aggregate is 7.713/86, and it
improves linear-grid edge MAE in all six 192–768 px tests without the
half-plane model's corner collapse. The gain is real but small: one isotropic
second moment cannot identify anisotropic curvature or multiple boundaries.
Storing the full `xx`/`yy`/`xy` tensor resolves that missing orientation. The
full-moment grid reaches 6.034 MAE in 0.655 ms at 8 px and 5.316 in 1.283 ms on
the normal workload, using 1,503.0 KiB. Its six-font result is 7.453/82,
effectively the dense SAT's 7.431/76 at 33% of its memory. The largest change
is magnification: across `A` and `S` at 192–768 px it scores 3.071–6.833 edge
MAE, versus 8.983–16.902 for the linear grid and 7.519–15.433 for the radial
variant. A second `RGB8` texture raises normal GPU time only 8% over radial
moments in this paired run. This is the strongest fixed-cost, single-representation
result in the moment family.
For exact original-curve strips, a six-level conservative y-interval index
reduces the tiny DejaVu workload from 7.598 to 5.952 ms without changing a
pixel in axis-aligned, rotated, or perspective regression scenes. Storage rises
from 767.0 to 799.0 KiB. On Rubik Dirt it reduces 213.993 ms to 155.493 ms, but
duplicated interval references raise storage from 2,463.0 to 3,399.0 KiB. Local rejection helps
substantially, yet dense horizontal detail still leaves hundreds of candidates
per pixel; indexing alone does not make pathological exact integration viable.
Packing all six full-moment bytes into one `RGB16UI` texel preserves output and
the 1,503.0 KiB logical allocation exactly, but is slower on this GPU. Normal
GPU p50 rises from 1.276 to 1.377 ms and 8 px rises from 0.656 to 0.717 ms.
Integer extraction costs more than the eliminated second normalized-texture
fetch, so the simpler two-`RGB8` representation remains preferred.
Extending the exact moment set through total degree three gives a complete
ten-term cubic reconstruction. It improves ordinary DejaVu MAE from 5.316 to
4.695 and 8 px MAE from 6.034 to 5.642, while raising 8 px GPU p50 from 0.655
to 0.956 ms and storage from 1,503.0 to 2,014.9 KiB. Its six-font tiny result
is 7.329/77, narrowly ahead of both the quadratic grid's 7.453/82 and SAT's
7.431/76. The result reverses under extreme magnification: cubic edge MAE is
4.426–11.131 at 192–768 px versus quadratic's 3.071–6.833. Higher moments
better approximate broad pixel energy, but an unconstrained cubic density
rings when a pixel resolves the discontinuity inside one 64×64 base cell.
A separate spectral experiment removes the spatial grid entirely. It stores DC
plus 84 complex half-plane Fourier modes through frequency six—680 bytes per
unique glyph—and applies the exact sinc response of both derivative-derived
pixel axes in the fragment shader. Its six-font 8 px score is 13.464/203,
beating the coverage pyramid's 26.920/289 and approaching combined SDF+SAT's
12.756/228 with much smaller representation storage. Dense 8 px GPU p50 is
1.144 ms and ordinary p50 is 2.429 ms; total ordinary allocation is 750.9 KiB,
mostly the shared 96-byte glyph instances rather than coefficients. A
separable DFT reduced build time from 129.295 to 16.805 ms. Bandwidth is the
hard limit: a rotated 48 px `S` scores 30.638 edge MAE, and 384–768 px cases
score 38.762–45.122. Analytic footprint filtering prevents aliasing but cannot
recover frequencies that the compact global basis did not store.
Rank-eight separable integration is a stronger compact spatial result. An SVD
factorization of exact 64×64 cell energy stores prefix integrals of eight x/y
factor pairs, reducing each rectangular footprint to eight packed texture
reads. It scores 8.956/89 across the six-font 8 px corpus, close to SAT's
7.431/76, and handles the CJK glyph at 3.160/22. Dense 8 px GPU p50 is 0.203 ms
and ordinary p50 is 0.474 ms; total allocations are 832.5 KiB, with 4,160
texture bytes per unique glyph. Build time is 25–27 ms. Like other finite
fields it fails magnification: 192–768 px edge MAE is 26.241–30.690. A rotated
48 px case scores 15.226 because the current query integrates the axis-aligned
UV bound rather than the true pixel parallelogram.
Half-float prefix factors improve the low-rank result without a detectable
quality penalty. The six-font corpus changes from 8.956/89 to 8.904/88, while
8 px GPU p50 falls from 0.203 to 0.115 ms and ordinary p50 from 0.470 to
0.214 ms. Per-glyph factor storage halves from 4,160 to 2,080 bytes; total
ordinary allocation falls only from 832.5 to 783.7 KiB because the shared
transform/color instance stream dominates. Prefix subtraction is therefore
not precision-limited at the tested minification scales.

## Methods compared

1. **Bitmap atlas:** 48 px grayscale coverage, one `R8` atlas, 32-byte instances.
2. **SDF atlas:** 96 px continuous-outline signed distances, one `R16F` atlas with a 12 px band, derivative antialiasing, and 32-byte instances. Distances use analytic closest points on the original TTF lines and quadratics rather than an EDT of thresholded raster coverage.
3. **Slug bands:** a paper/reference-guided implementation of Eric Lengyel's Slug coverage algorithm. Sixteen horizontal and vertical bands select sorted quadratic curves for early exit; the shader analytically integrates two axial coverage estimates. Unique-glyph metadata keeps repeated instances at 16 bytes. See the [JCGT paper](https://jcgt.org/published/0006/02/02/) and [public reference shaders](https://github.com/EricLengyel/Slug).
4. **Cell-seeded analytic coverage (CSAC):** the new method. A 4×4 object-space grid stores a winding seed and nearby edge list. The vertex shader fetches unique-glyph metadata, so repeated instances are 16 bytes. Boundary fragments solve only local curves; interior/exterior winding starts from the cell seed.
5. **Adaptive bands:** Slug-style analytic coverage with independently selected 16–64 band counts per glyph axis and local `u16` indices. It targets at most 32 curves per band until reaching the cap.
6. **Scale-aware LOD:** uses adaptive analytic coverage at or below 10 px, continuous SDF above 10 px through 192 px, and analytic coverage again above 192 px. Tiny and extreme instances share one analytic store/draw; empty paths are skipped.
7. **Gradient-corrected SDF:** stores continuous signed distance in `R16F` and analytic closest-curve gradient direction in `R8`. The nearest samples reconstruct a local first-order Taylor plane, replacing scalar bilinear interpolation without adding draws.
8. **Curvature-corrected SDF experiment:** estimates a second-order distance term from four neighboring gradient directions. It uses the same atlas storage, but nearest-feature discontinuities make the finite-difference curvature noisy.
9. **Coverage pyramid:** a non-distance-field 192 px `R8` coverage atlas with a full mip chain and 32 texel glyph guards. Hardware derivative LOD and a -1 level bias provide fast prefiltered minification in one lookup.
10. **Tessellated vector mesh:** converts original outlines to cached fill triangles at 0.25 font-unit tolerance. Repeated glyphs are compact transform instances grouped into one indexed instanced draw per unique glyph. Eight-sample coverage handles tiny sizes; above 10 px, cached contour strips expand toward a 0.75 px screen-space fringe and interpolate alpha.
11. **Summed Area Table:** rasterizes at 192 px and stores a two-dimensional prefix sum in `R32F`. Four bilinear prefix samples recover an exact rectangular average for the derivative-sized source footprint, avoiding discrete mip-level approximation.
12. **Cubic SDF:** prefilters the 96 px continuous-outline distance samples into separable cubic B-spline coefficients. Four hardware-bilinear reads reconstruct the 4×4 neighborhood with the same `R16F` storage as scalar SDF. The fetch reduction follows [GPU Gems 2, Chapter 20](https://developer.nvidia.com/gpugems/gpugems2/part-iii-high-quality-rendering/chapter-20-fast-third-order-texture-filtering).
13. **Implicit quadratic geometry:** fills cached straight-chord meshes, then uses sparse implicit Bézier correction triangles and analytic line fringes. It is atlas-free and avoids per-fragment curve searches.
14. **Combined SDF + SAT:** spatially packs an `R32F` SDF and its coverage prefix table into one texture. A footprint branch uses SDF for magnification and four-sample SAT filtering for minification.
15. **Packed SDF + SAT:** stores half-float SDF and a high/low split normalized prefix table in `RGB16F`, testing lower accounted storage without sacrificing SAT subtraction precision.
16. **Direct outline:** stores original TTF segments in a floating-point texture and evaluates winding and closest quadratic distance directly in each glyph-quad fragment. It has no atlas resolution or tessellation tolerance and submits every glyph in one draw.
17. **Outline BVH:** a stackless per-glyph hierarchy that jointly prunes curve groups unable to improve closest distance or cross the winding ray. It reproduces direct-outline pixels exactly without a fixed grid.
18. **Analytic scanline strips:** splits quadratics at vertical extrema and decomposes non-zero-winding interiors into spans bounded by two original curves. Adjacent spans with the same boundaries merge. Each fragment clips the strip to the pixel and applies two-point Gaussian integration to analytic horizontal coverage.
19. **Random-access strip cells:** stores the same strips once, then maps each glyph fragment through an 8×8 object-space grid to a local strip-index program. It emits one complete glyph alpha from one bounding-box quad, so normal source-over blending replaces additive per-strip compositing. This adapts the cell-program structure of [Nehab and Hoppe](https://www.microsoft.com/en-us/research/publication/random-access-rendering-of-general-vector-graphics/) to analytic span integrals.
20. **Implicit curve quadrature:** keeps the sparse chord mesh and correction triangles, but reconstructs each implicit quadratic at a 4×4 subpixel grid instead of applying one derivative-smoothed threshold. It is a boundary-local test inspired by [quadrature prefiltering](https://www.microsoft.com/en-us/research/?p=151608).
21. **Outline reference:** evaluates non-zero winding on the original line and quadratic segments at an 8×8 screen-space sample grid. It shares the normal scene transforms and depth path, but is intentionally too slow for production use.
22. **Exact strip area:** reuses analytic scanline strips but integrates the clipped area between their quadratic boundaries in closed form for axis-aligned and affine-transformed text. Its perspective path currently falls back to 4×4 screen-space sampling.
23. **Analytic Haar tree:** computes exact child-cell energy from original TTF contours and stores a packed adaptive quadtree refined only along boundaries. Four tree traversals at each of two adjacent derivative-selected depths reconstruct a trilinear multiresolution sample.
24. **Integrated area tree:** intersects the derivative-sized pixel rectangle with the analytic quadtree. Fully contained cells contribute their stored average times intersection area, partial internal cells descend, and partial finest-level cells use their exact aggregate as a uniform residual.
25. **Moment area tree:** stores exact area plus the normalized covered centroid of each quadtree child. Partial cutoff cells reconstruct a linear density matching those zeroth and first moments, whose overlap with the pixel rectangle is integrated in closed form.
26. **Moment grid:** stores exact area and covered centroid in a 64×64 `RGB8` texture-array layer per glyph. Exact moment aggregation creates its mip levels; a derivative-selected fixed 5×5 neighbourhood integrates linear cell densities with no tree traversal.
27. **Moment edge grid:** derives a local edge normal from each moment cell's centroid direction. A closed-form projected-square CDF and inverse place a half-plane with exactly the stored area, then integrate its overlap with the pixel footprint.
28. **Second-moment grid:** stores exact radial spread in a fourth 8-bit channel. A quadratic density fitted to area, centroid, and radial second moment remains analytically integrable over the pixel rectangle with the same bounded 5×5 query.
29. **Full-moment grid:** stores exact `xx`, `yy`, and `xy` moments in a second `RGB8` grid. A general anisotropic quadratic density matches the complete symmetric tensor and remains closed-form integrable with fixed bounded work.
30. **Interval-indexed strips:** builds six conservative y-bin levels over exact curve strips. A derivative-selected bin contains every strip that can overlap the footprint, reducing exact integrations without changing the representation or coverage result.
31. **Packed full-moment grid:** bit-packs the same six 8-bit moment channels into one `RGB16UI` texel. One integer fetch replaces two normalized fetches, after which shifts and masks recover the identical quadratic coefficients.
32. **Cubic-moment grid:** stores all ten Cartesian moments through total degree three in `RGB8 + RGB8 + RGBA8`. A complete orthogonal cubic density is integrated in closed form over each pixel/cell intersection using the same bounded 5×5 query.
33. **Spectral glyph:** stores a conjugate half-plane of low-frequency complex Fourier coefficients for covered area. The shader multiplies each mode by the exact sinc response of the two local pixel derivative axes, directly evaluating average energy under affine scale and rotation.
34. **Low-rank integral:** factorizes an exact 64×64 coverage matrix into eight separable components, prefix-integrates both axes, and packs the resulting 1D functions into two `RGBA32F` arrays. Eight filtered reads recover an axis-aligned rectangular average.
35. **Half low-rank integral:** stores the identical rank-eight prefix factors and uses the identical query in `RGBA16F`. It isolates bandwidth/storage gains from half-float cancellation error.
36. **Curve-residual area tree:** stores exact area in a sparse quadtree, but retains original scanline strips at boundary leaves. Whole nodes answer coarse footprints while small boundary footprints fall through to exact curve integration.
37. **Legendre glyph:** integrates original line and quadratic contours directly into a 171-mode total-degree triangular shifted-Legendre basis using Green's theorem. Fifty `RGBA16F` texels store each glyph; closed-form basis antiderivatives evaluate average energy over the derivative-derived pixel box.
38. **Spline area tree:** treats exact sparse dyadic cell averages as compact linear B-spline coefficients. The shader integrates every overlapping tent over the derivative-sized pixel box at two adjacent scales.
39. **Multi-channel SDF:** colours smooth outline spans cyan, magenta, and yellow, stores exact line/quadratic distances in `RGB8`, and reconstructs the boundary from the median. Dense decorative and CJK outlines use conservative all-channel scalar encoding to avoid colour collisions.
40. **Signed displacement field:** stores normalized closest-outline `dx`, `dy`, and signed distance in packed `RGB10`. The shader uses the vector as a local normal, transforms it by the transposed screen-to-atlas Jacobian, and converts design distance to a locally screen-correct distance.
41. **Covariant SDF:** retains bilinearly sampled scalar `R16F` distance but fetches the analytic `R8` normal from the nearest texel. The normal transforms covariantly through the local derivative Jacobian, separating stable distance interpolation from transform-correct antialiasing.
42. **Unit-normal SDF:** packs signed-distance unit normal x/y and signed distance into one `RGB8` texel. The filtered normal is renormalized and transformed covariantly, providing a one-fetch local edge model.
43. **EWA coverage:** derives a local source-space pixel ellipse from UV derivatives, chooses a coverage-pyramid mip from its minor axis, and takes eight Gaussian-weighted samples along the residual major axis.
44. **Affine coverage quadrature:** maps each screen pixel to its derivative-derived atlas-space parallelogram and integrates it with sixteen midpoint samples. A mip selected for each sub-footprint supplies unresolved detail without changing the pixel's affine shape.
45. **Triangle area integration:** tessellates glyph volume into non-overlapping triangles organized in a stackless BVH. Nodes wholly inside the pixel contribute stored area directly; boundary leaves are clipped analytically against the derivative-derived pixel parallelogram.
46. **Edge flux integration:** maps original directed line/quadratic edges into the derivative-defined unit pixel. Green's theorem reduces covered area to closed-form integrals of clamped horizontal span against `dy`, without tessellating or sampling the interior.
47. **Polygon-union flux:** resolves the TTF nonzero fill into a directed polygon boundary through tessellation, removes all shared interior edges, and applies the same analytic line-flux integral without retaining the interior mesh.
48. **Half edge flux:** stores original directed line/quadratic edges in `RGBA16F` rather than `RGBA32F`, then executes the identical analytic flux shader. This isolates half-precision coordinate quantization from the area formulation.
49. **Packed edge flux:** quantizes six control-point coordinates to ten bits relative to the glyph bounds and packs them plus the curve flag into one `RG32UI` texel. The shader reconstructs each edge before applying the same analytic area integral.
50. **Flux BVH:** stores original edges in a stackless bounds hierarchy whose nodes aggregate endpoint delta. Fragments reject nodes outside the transformed pixel and consume a wholly right-side, vertically enclosed subtree as exact summed `dy` flux.
51. **Compact flux BVH:** separates deliberately inflated `RGBA16F` node bounds from full-precision leaf geometry and boundary moments. Quantization can only make traversal more conservative, never change accepted coverage data.

### Compact flux BVH experiment

Compact and full Flux BVH produced identical pixels across all four 8 px
glyphs, 192/768 px magnification, and rotation. On Rubik Dirt it measured
69.829 ms and 2,495.0 KiB versus 58.836 ms and 2,815.0 KiB for full nodes.
On DejaVu it measured 8.493 ms and 765.6 KiB versus 8.174 ms and 799.0 KiB.
The split saves 320 KiB on the dense font while retaining full-quality edge
data, but the second texture fetch costs throughput.

### Flux BVH experiment

Before the straight-line specialization, the BVH produced the same measured
MAE/max as full edge flux in all four 8 px font cases, at 192 px and 768 px,
and under 32 px rotation. The smaller exact line integral changes floating-point
order only slightly: the largest observed MAE shift was 0.020. Conservative
transformed node bounds preserve the analytic calculation; subtree acceptance
changes traversal work, not the coverage model.

After adding six exact boundary moments to each already allocated node, tiny
Rubik Dirt measured 58.836 ms and 2,815.0 KiB versus 144.984 ms and 1,439.0 KiB
for linear edge iteration: a 58% speedup on the dense decorative outline.
Wholly interior nodes now contribute their transformed Green-theorem integral
without descending. The extra tests and traversal lose on simpler workloads:
DejaVu measured 8.175 ms versus 5.534 ms; the earlier endpoint-only traversal
also measured 11.223 ms versus 9.095 ms on Dancing Script and 4.624 ms versus
3.443 ms on IPA Gothic's Latin lorem glyphs. This is a strong dense-outline
specialist, with the expected hierarchy memory and ordinary-font overhead.

### Packed edge flux experiment

At 8 px its CPU-32x edge MAE/max was 0.464/2 for DejaVu `S`, 0.312/1 for
Dancing Script `g`, 0.659/2 for Rubik Dirt `R`, and 2.692/8 for IPA Gothic
`語`. Rotation measured 0.713/3. Coordinate quantization becomes visible under
strong magnification: 4.756/19 at 192 px and 17.713/87 at 768 px, compared with
0.797/8 and 5.918/32 for full-float edge flux.

On tiny DejaVu it measured 6.012 ms and 738.2 KiB versus 5.534 ms and 747.6
KiB. The instance stream dominates this small active glyph set even after
removing short-row texture padding. On Rubik Dirt it measured about 151.2 ms
and 911.0 KiB versus 144.984 ms and 1,439.0 KiB. The representation quarters
segment storage, but integer unpacking and six coordinate reconstructions cost
more than the saved fetch bandwidth on this GPU. It is a useful minimum-VRAM
option, not the fastest default.

### Half edge flux experiment

At 8 px the half and full variants produced identical CPU-32x edge MAE/max on
all four tested fonts: 0.429/2 for DejaVu `S`, 0.062/1 for Dancing Script `g`,
0.634/2 for Rubik Dirt `R`, and 2.788/7 for IPA Gothic `語`. The rotated 32 px
case changed from 0.235/2 to 0.282/2. At 192 px it changed from 0.797/8 to
1.127/11, and at 768 px against CPU-4x from 5.918/32 to 6.102/32.

DejaVu tiny text measured 5.534 ms and 741.3 KiB, identical in
time to full precision at 5.534 ms and 747.6 KiB; the instance stream dominates
this small active glyph set. Rubik Dirt measured 143.623–144.022 ms and
1,087.0 KiB versus 144.984 ms and 1,439.0 KiB. Half storage therefore saves
352 KiB and a small amount of bandwidth on the dense font, with very modest
quality loss at strong magnification.

### Polygon-union flux experiment

Extracting the tessellated union boundary independently verifies the flux
formulation and provides topology that cannot contain multiply covered source
contours. At 8 px its CPU-32x edge MAE/max was 0.536/2 for DejaVu `S`, 0.125/1
for Dancing Script `g`, 0.634/2 for Rubik Dirt `R`, and 2.788/7 for IPA Gothic
`語`. Rotation measured 0.409/1. At 192 px DejaVu measured 2.642/8; at 768 px
it measured 11.019/50 against the deliberately coarse CPU-4x check, exposing
the finite polygon approximation more than original quadratics.

With its dedicated straight-edge shader, DejaVu tiny text measured 18.486 ms
and 831.0 KiB, versus 5.534 ms and 747.6 KiB for original-curve flux. On Rubik
Dirt it measured 106.648 ms and 1,423.0 KiB versus 144.984 ms and 1,439.0 KiB.
The dense polygonal font benefits strongly from resolving curves into lines
and compiling out the quadratic path. Original quadratics remain the better
ordinary-font default; the union representation also independently validates
the analytic flux result and handles pathological contour topology.

### Edge flux integration experiment

Flux provides a compact direct area integral using two `RGBA32F` texels per
original segment and one quad per glyph. A transformed near-linear root needed
a scale-appropriate epsilon; after that correction, axis-aligned 8 px CPU-32x
edge MAE/max was **0.429/2** for DejaVu `S`, **0.062/1** for Dancing Script `g`,
**0.634/2** for Rubik Dirt `R`, and **2.788/7** for IPA Gothic `語`. A rotated
32 px `S` measured **0.235/2**, confirming the derivative-local affine basis.

At 192 px DejaVu measured 0.797/8 against CPU-16x. At 768 px it measured
5.918/32 against CPU-4x; much of that reported difference is the coarse binary
reference step, while the analytic result remains smooth. The technique retains
original quadratics, so it has no finite atlas resolution or tessellation scale.

The compressed three-row affine instance stream leaves perspective to the
camera matrix and saves 16 bytes per glyph. DejaVu tiny text measured
**5.534 ms** median GPU time and **747.6 KiB**, versus 7.598 ms and 767.0 KiB
for exact strips. Rubik Dirt measured **144.984 ms** and **1,439.0 KiB**, versus
213.993 ms and 2,463.0 KiB. Build time was about 6 ms for DejaVu and 10 ms for
Rubik Dirt.
This is the strongest all-scale analytic performance/accuracy result from the
current experiments, although very detailed fonts still leave substantial
per-fragment edge work.

### Triangle area integration experiment

This is a direct volumetric answer to pixel energy: curves are tessellated once,
then rendering integrates filled triangles rather than evaluating the original
boundary or sampling an atlas. A stackless BVH stores total covered area at
every branch. Disjoint branches are skipped, enclosed branches contribute in
one step, and only intersected leaves require polygon clipping.

Accuracy was excellent against CPU-32x outline sampling. Axis-aligned 8 px edge
MAE/max was 0.536/2 for DejaVu `S`, 0.125/1 for Dancing Script `g`, 0.634/2 for
Rubik Dirt `R`, and 2.808/7 for IPA Gothic `語`. A rotated 32 px DejaVu `S`
measured 0.409/1. This confirms that area-wise integration of a tessellated
glyph volume is practical and transform-covariant.

Performance is not competitive in this form. The BVH reduced a single 8 px
DejaVu `S` from 0.518 ms to 0.340 ms, but repeated tiny-text runs measured
39.280–39.328 ms median GPU time and 1,007.0 KiB. Exact scanline strips measured
7.598 ms and 767.0 KiB on the same workload. Triangle tessellation trades
Bézier math for many overlapping spatial bounds, so a more specialized volume
partition would be needed for production.

### Affine coverage quadrature experiment

Fixed 4x4 quadrature over the true pixel parallelogram materially improved the
average-energy result. On the rotated 3.8x by 0.45x DejaVu `S`, CPU-32x edge
MAE/max was **12.630/83**, versus 23.247/92 for EWA and 25.554/83 for the plain
coverage pyramid.

At axis-aligned 8 px, affine/pyramid MAE was 20.320/25.077 for DejaVu `S`,
11.059/22.333 for Dancing Script `g`, 24.878/28.415 for Rubik Dirt `R`, and
9.562/25.612 for IPA Gothic `語`. The consistent improvement suggests that
explicitly integrating the output pixel is more important than fitting an
elliptical kernel for these tiny glyphs.

The cost tracks the fixed sample count. Three DejaVu tiny-text runs measured
0.188–0.204 ms median GPU time, versus 0.049 ms for EWA and 0.045 ms for the
coverage pyramid. All three now use the same 2,100.3 KiB coverage pyramid after
compressing affine glyph instances. This is
a quality-first fixed-work method rather than the best performance point.

### EWA coverage experiment

EWA targets average pixel energy rather than outline reconstruction. On a 9 px
glyph rotated, stretched 3.8×, and compressed to 0.45× on the other axis, it
improved CPU-32× edge MAE from coverage pyramid's 25.554 to 23.247, although
maximum error rose from 83 to 92. The perspective contract also passed without
a view-specific path.

Axis-aligned 8 px results were mixed. Relative to the coverage pyramid, EWA
measured 31.192 versus 25.077 MAE for DejaVu `S`, 23.056 versus 22.333 for
Dancing Script `g`, exactly 28.415 for both on Rubik Dirt `R`, and exactly
25.612 for both on IPA Gothic `語`. The technique is therefore useful mainly
for anisotropic footprints, not as a general replacement for trilinear mip
sampling.

Three repeated DejaVu runs measured 0.072–0.080 ms median GPU time versus
0.069–0.070 ms for the coverage pyramid, with identical 2,100.3 KiB storage.
Rubik Dirt measured 0.087–0.094 ms versus 0.076–0.088 ms, with identical
3,465.7 KiB. Its bounded derivative/eigenvalue work adds little on the tested
GPU, while the eight taps activate only when residual anisotropy is material.

### Unit-normal SDF experiment

Separating normal direction from displacement magnitude made filtered vectors
more stable. With RGB8, rotated similarity-transform MAE/max was **6.147/28**
and severe anisotropic MAE/max was **6.068/49**, versus two-texture covariant
SDF's 5.284/28 and 6.125/83. The packed field slightly sacrifices similarity
mean error but halves the anisotropic worst-pixel error.

At 8 px it measured 14.643, 39.000, 24.902, and 27.154 MAE on DejaVu,
Dancing Script, Rubik Dirt, and IPA Gothic. At 192 px the values were 8.989,
11.073, 45.305, and 14.142. Scalar SDF measured 21.296, 64.062, 45.902,
46.878 and 14.636, 17.896, 54.236, 11.912 respectively. Thus the only mean
regression against scalar was the magnified CJK case.

Three DejaVu runs measured 0.171–0.184 ms median GPU time, 1,503.0 KiB, and
41 ms builds; scalar measured 0.155–0.176 ms and 1,247.0 KiB, while two-texture
covariant SDF measured 0.214–0.217 ms at the same 1,503.0 KiB. Rubik Dirt
measured 0.195–0.210 ms versus scalar's 0.171–0.173 ms. An RGB10 trial improved
magnified quality by roughly 1–3 MAE but required 1,759.0 KiB without a clear
timing benefit, so RGB8 is retained as the stronger overall trade-off.

### Covariant SDF experiment

This isolates the successful part of signed displacement fields while avoiding
bilinear interpolation of full closest-point vectors. Against the CPU 32×
reference, rotated similarity-transform MAE/max improved from scalar SDF's
17.614/40 and displacement's 7.677/108 to **5.284/28**. Under the severe
rotated anisotropic transform, scalar measured 18.083/94, displacement
9.227/118, and covariant SDF **6.125/83**.

At 8 px it improved or closely matched displacement across DejaVu Sans,
Dancing Script, Rubik Dirt, and IPA Gothic. At 192 px it measured 5.761 MAE
for DejaVu `S`, 8.319 for Dancing Script `g`, 44.453 for Rubik Dirt `R`, and
11.523 for IPA Gothic `語`; scalar SDF measured 14.636, 17.896, 54.236, and
11.912 respectively.

Three repeated DejaVu runs measured 0.214–0.229 ms median GPU time, 1,503.0
KiB, and 42–47 ms builds, versus scalar SDF's 0.157–0.177 ms, 1,247.0 KiB,
and 45–47 ms. Rubik Dirt measured 0.245–0.249 ms versus 0.172–0.178 ms. The
extra normal lookup costs roughly 0.06–0.07 ms in this workload, but provides
the best transformed SDF accuracy tested so far and avoids the displacement
field's worst-pixel regressions.

### Signed displacement-field experiment

The covariant-normal reconstruction substantially improved mean edge error
under transformed text. Against the CPU 32× reference, a rotated similarity
transform improved from scalar SDF's 17.614 MAE to 7.677; a severe rotated
anisotropic transform improved from 18.083 to 9.227. Worst pixels were worse
(40→108 and 94→118), exposing discontinuities where bilinear interpolation
mixes vectors belonging to different nearest outline features.

The improvement also held at 8 px across the font corpus: DejaVu `S`
21.296→14.607, Dancing Script `g` 64.062→37.375, Rubik Dirt `R`
45.902→26.073, and IPA Gothic `語` 46.878→27.500. At 192 px the result was
mixed: DejaVu and Rubik improved, while Dancing Script was approximately even
and IPA Gothic worsened from 11.912 to 18.119.

Three repeated DejaVu Sans runs measured 0.174–0.192 ms median GPU time versus
0.153–0.170 ms for scalar SDF. Reported GPU storage was 1,759.0 KiB versus
1,247.0 KiB, and builds were slightly faster at about 40–42 ms versus 45–46
ms. Packed `RGB10` retained essentially the same mean quality as the initial
`RGB16F` experiment while avoiding its roughly 0.31 ms median and 2,393.5 KiB
storage cost.

### Multi-channel SDF experiment

Repeated 40-frame focused runs show that MSDF costs modestly more than the
scalar `R16F` SDF. On DejaVu Sans, median GPU time was 0.188 ms versus
0.155 ms, atlas memory was 1,503.0 KiB versus 1,247.0 KiB, and builds were
about 45 ms for both. On Rubik Dirt the medians were 0.210 ms versus 0.179 ms,
while atlas construction rose to about 307 ms from 239 ms.

At 384 px, MSDF reduced the worst reference difference for `A` from 255 to
139 alpha levels and for `M` from 255 to 151. Mean edge error was slightly
worse: the aggregate for `A/M/S` was 68.457 versus 56.515. The rough Rubik
Dirt `R` is a negative case: even conservative scalar encoding in `RGB8`
measured 105.073 mean edge error at 192 px versus 54.236 for scalar `R16F`.
MSDF is therefore useful for ordinary sharp corners, not a universal
replacement for a higher-precision scalar field on dense artistic outlines.

## Large-text benchmark

Command:

```sh
cargo run --release -p text-render-lab --bin benchmark
```

Configuration:

1. Font: DejaVu Sans TTF.
2. Workload: 40 Lorem Ipsum paragraphs, 9,280 input glyph instances and 7,840 visible glyph quads.
3. Target: windowless 1440×900 single-sample OpenGL pbuffer.
4. Build: optimized release profile with thin LTO.
5. Sampling: eight warm-up frames and 40 measured frames per renderer.
6. GPU: AMD Radeon Graphics (Renoir, radeonsi/ACO), OpenGL 4.6, Mesa 26.1.5.
7. GPU durations: `GL_TIME_ELAPSED` query p50/p95. CPU submission excludes the explicit synchronization used by the benchmark harness.
8. VRAM: exact application allocations for textures and buffers; driver bookkeeping and source TTF bytes are excluded.

| Renderer | GPU p50 | GPU p95 | CPU submit p50 | VRAM | Draws | Triangles |
|---|---:|---:|---:|---:|---:|---:|
| Bitmap atlas | 0.155 ms | 0.179 ms | 0.001 ms | 309.0 KiB | 1 | 15,680 |
| Coverage pyramid | 0.166 ms | 0.191 ms | 0.001 ms | 1,610.3 KiB | 1 | 15,680 |
| Summed Area Table | 0.322 ms | 0.343 ms | 0.002 ms | 4,351.0 KiB | 1 | 15,680 |
| SDF atlas | 0.191 ms | 0.244 ms | 0.001 ms | 757.0 KiB | 1 | 15,680 |
| SDF + SAT atlas (2026-08-05) | 0.641 ms | 0.676 ms | 0.004 ms | 2,302.0 KiB | 1 | 15,680 |
| Packed SDF + SAT (2026-08-05) | 1.457 ms | 1.511 ms | 0.004 ms | 1,788.5 KiB | 1 | 15,680 |
| Gradient SDF | 0.297 ms | 0.332 ms | 0.002 ms | 1,013.0 KiB | 1 | 15,680 |
| Curvature SDF | 0.356 ms | 0.381 ms | 0.002 ms | 1,013.0 KiB | 1 | 15,680 |
| Tessellated mesh | 1.716 ms | 1.806 ms | 0.004 ms | 388.0 KiB | 24 | 2,897,920 |
| Slug bands | 3.672 ms | 3.768 ms | 0.007 ms | 159.5 KiB | 1 | 15,680 |
| Cell-seeded analytic | 5.677 ms | 5.754 ms | 0.007 ms | 163.5 KiB | 1 | 15,680 |
| Adaptive bands | 3.652 ms | 3.719 ms | 0.006 ms | 154.5 KiB | 1 | 15,680 |
| **Scale-aware LOD** | **0.219 ms** | **0.249 ms** | **0.002 ms** | **757.0 KiB** | **1** | **15,680** |
| Direct outline (2026-08-05) | 6.969 ms | 7.004 ms | 0.012 ms | 230.4 KiB | 1 | 15,680 |
| Outline BVH (2026-08-05) | 11.917 ms | 11.998 ms | 0.010 ms | 278.4 KiB | 1 | 15,680 |
| Implicit quadrature (2026-08-05) | 2.945 ms | 2.991 ms | 0.005 ms | 268.9 KiB | 120 | 765,080 |
| **Scanline strips (2026-08-05)** | **1.034 ms** | **1.053 ms** | **0.009 ms** | **154.5 KiB** | **24** | **211,280** |
| Strip cells (2026-08-05) | 2.529 ms | 2.578 ms | 0.006 ms | 475.1 KiB | 1 | 15,680 |

One-time renderer construction is measured separately from frame submission:

| Renderer | One-time build |
|---|---:|
| Bitmap atlas | 30.428 ms |
| Coverage pyramid | 25.704 ms |
| Summed Area Table | 26.102 ms |
| SDF atlas | 42.949 ms |
| SDF + SAT atlas (2026-08-05) | 46.698 ms |
| Packed SDF + SAT (2026-08-05) | 49.825 ms |
| Gradient SDF | 43.152 ms |
| Curvature SDF | 42.455 ms |
| Tessellated mesh | 1.259 ms |
| Slug bands | 0.972 ms |
| Cell-seeded analytic | 1.016 ms |
| Adaptive bands | 0.809 ms |
| Scale-aware LOD | 42.156 ms |
| Direct outline (2026-08-05) | 0.815 ms |
| Outline BVH (2026-08-05) | 0.621 ms |
| Implicit quadrature (2026-08-05) | 0.813 ms |
| Scanline strips (2026-08-05) | 0.729 ms |
| Strip cells (2026-08-05) | 6.604 ms |

The continuous SDF builder uses scanline winding and spatially binned distance
candidates. It does not run during `render()`, and layout changes containing
only already-seen glyphs do not rebuild it. Empty glyphs such as spaces are
tracked explicitly so they cannot invalidate the cache.

## Recent focused comparisons (2026-08-06)

These focused runs use the same DejaVu Sans dense workload and single-sample
headless context, but should be compared within each row group rather than
against the older full-table run above.

| Renderer | GPU p50 | VRAM | Build |
|---|---:|---:|---:|
| Integrated area tree | 3.49 ms | 1,279.0 KiB | 40.0 ms |
| Exact area strips | 8.68 ms | 767.0 KiB | 8.0 ms |
| Curve-residual area tree | 6.24 ms | 1,090.2 KiB | 14.5 ms |
| Fourier spectral glyph | 2.43 ms | 750.9 KiB | 19.6 ms |
| Legendre glyph | 1.11 ms | 744.4 KiB | 8.1 ms |

The curve-residual tree is an intentional middle point: it is slower than a
finite integrated tree but recovers original-curve accuracy when magnified.
The Legendre basis is cheaper than Fourier, but the six-font 8 px corpus still
favours Fourier at 13.464 MAE / 203 maximum-alpha sum versus Legendre's
15.788 / 207. The rotated 48 px `S` comparison is nearly tied in mean error
(30.638 Fourier, 30.150 Legendre), though Fourier has the lower maximum error
(105 versus 138). Direct outline construction takes a median 8.1 ms on DejaVu
Sans and 50.6 ms on Rubik Dirt, down from 11.4 and 91.4 ms for the former
48-cell projection.

The spline-area experiment is a useful rejection. It uses the same 33,720
nodes and 1,279.0 KiB as analytic Haar, but costs 3.137 ms instead of 0.902 ms
and raises ordinary reference MAE from 13.036 to 38.725. Exact cell averages
are already box-filtered measurements; treating them as spline control points
applies a second low-pass filter. A viable spline representation would need
native prefiltered coefficients rather than reinterpretation of Haar scaling
values.

For this font subset, CSAC stores 404 unique segments, 384 cells, and 2,185 local indices. A fragment sees 5.7 candidate edges on average and 14 at worst.

## Interpretation

1. Bitmap and SDF remain much faster for ordinary 16 px text because their fragment shaders perform one filtered lookup. SDF is still tied to a finite sampling grid, but its samples now encode the continuous outline accurately.
2. Analytic scanline strips are the strongest single-representation scale-independent result. Adaptive bands remain compact for complex outlines, but strips are faster and substantially more accurate on the ordinary and mixed workloads.
3. CSAC did not beat Slug: it is 55% slower at p50 and uses 2.5% more VRAM. Reducing the candidate list is not enough to offset exact closest-point cubic solving and cell-seed transport.
4. This negative result is useful: for original-curve rendering, Slug's axial coverage integral is a better primitive than exact signed distance on this GPU and workload. CSAC remains included so the failed trade-off can be inspected and reproduced.
5. Repeated instances are 16 bytes in all three analytic renderers. Their acceleration data is stored once per unique glyph, so the analytic VRAM advantage grows with repeated text.
6. Scale-aware LOD remains a useful sampled/analytic baseline, but scanline strips now provide better tiny and extreme accuracy without scale thresholds and beat LOD on the mixed workload.
7. The independent CPU oracle overturns the earlier gradient/cubic conclusion. Neither reconstruction consistently beats scalar SDF at magnification, and all finite SDF variants trail vector geometry substantially in the tested large glyphs.
8. Curvature reconstruction remains a rejected extension: neighboring texels can refer to different closest curves, so direction differences are not stable curvature estimates.
9. The coverage pyramid remains a fast small-text frontier, but the independent oracle shows that its earlier advantage over vector mesh coverage was an artifact of using adaptive bands as the reference.
10. Tessellated mesh was the previous quality leader. Scanline strips now beat it on the six-font tiny aggregate and all six magnification cases while submitting far fewer ordinary triangles.
11. Standalone Summed Area Table reduces worst-pixel minification errors but does not consistently reduce mean error versus the pyramid.
12. Combined SDF + SAT is the strongest sampled all-scale result tested so far. It beats scalar SDF and the coverage pyramid on the four-size and six-font CPU-reference aggregates, costs 0.641 ms at 16 px, and uses 2,302 KiB.
13. Direct outline established a high-quality non-tessellated baseline: its four-font aggregate is 26.032 MAE at 8 px and 6.624 at 192 px. Its 6.969 ms dense-text cost rejects brute-force all-segment evaluation as a default.
14. A conventional stackless BVH is not that acceleration: it costs 11.917 ms on ordinary DejaVu versus 7.000 ms brute force, and 173.106 ms on Rubik Dirt versus 149.989 ms. Even with 22,032 unique rough-font segments, divergent traversal and node traffic outweigh curve pruning. The BVH remains useful as a precise negative boundary.
15. Analytic scanline strips are the strongest new single representation. They beat the mesh's quality at 8 px and magnification, cut ordinary dense triangles by 92.7%, halve VRAM, build in under a millisecond, and render 39% faster. Unlike an atlas, their curve boundaries do not lose precision when enlarged beyond the screen.
16. Their remaining complexity failure is Rubik Dirt: 12.8 million repeated strip triangles cost 36.2 ms versus mesh's 13.3 ms. Exact merging improved the initial strip result from 41.3 million triangles and 110 ms, but a better repeated-geometry batching strategy is still needed for pathological outlines.
17. Random-access strip cells remove the geometry explosion but not the work. Ordinary geometry falls from 211,280 to 15,680 triangles and 24 draws become one, yet cell-program traversal costs 2.529 ms and 475.1 KiB versus 0.973 ms and 154.5 KiB for geometry-driven strips in the paired run. On Rubik Dirt it costs 62.918 ms and 3,764.8 KiB versus strips at 37.200 ms and 1,850.5 KiB. Broad filled spans duplicate indices across cells, while divergent loops and texture indirection outweigh rasterization savings.
18. A 4×4 implicit-curve quadrature is another precise negative boundary. It costs 2.945 ms versus the original implicit shader's 2.970 ms in the paired run, with identical 268.9 KiB geometry. Four-font 8 px MAE changes from 58.405 to 58.485 rather than improving; the error is dominated by chord-fill sampling and overlapping add/subtract correction passes, not curve-threshold sampling density.
19. The analytic Haar tree demonstrates a useful third point between a mip pyramid and SAT. Analytic coefficients improve six-font tiny quality over the dense coverage pyramid while using 37% less total GPU memory, and it approaches SAT quality with 72% less memory. Its explicit tree traversal is 3.1× slower than SAT at 8 px and 4.9× slower than SAT at 16 px, so the result is a memory-for-bandwidth trade rather than a universal replacement.
20. Direct area-tree traversal verifies that aggregate interior energy can outperform a sampled SAT on the default DejaVu workload without evaluating Béziers per fragment: 8 px MAE falls from 14.296 to 8.156 at 72% lower memory. A footprint-relative traversal cutoff reduces its cost to 1.360 ms, about 10.5× SAT. Its six-font tiny aggregate is 13.161/131 versus SAT's 7.431/76, so coarse-cell residual approximation remains the accuracy limit and the default-font result does not generalize uniformly.
21. First moments are useful information rather than redundant metadata. Matching each cutoff cell's area and centroid reduces 8 px DejaVu MAE from 8.156 to 6.029 without changing tree depth or evaluating a curve per fragment. The added node texture raises storage from 1,279.0 to 1,823.0 KiB and GPU time from 1.625 to 2.289 ms in the paired run. Its six-font tiny result nearly matches dense SAT quality at 39% of the memory, while its normal-workload 5.297 MAE slightly beats exact strips at 60% of their GPU time.
22. The fixed moment grid retains nearly all of that cross-font quality while making work predictable. Its six-font 7.904/89 is only 0.473 MAE and 13 maximum-error levels behind SAT, at one quarter of SAT's storage. On ordinary text it is 9.1× faster than exact strips at nearly identical MAE. This isolates finite 64×64 magnification detail—not minification or outline complexity—as the representation's main remaining limit.
23. Surface and volume interpretations of the same moments have different failure modes. Area-matched half-planes improve default tiny and normal MAE and remain close to SAT across six fonts, but are twice the cost of linear density and degrade sharply when one cell contains a corner or multiple edges at extreme magnification. First moments identify an edge direction well; they do not prove that the cell contains only one edge.
24. A radial second moment is a safer refinement than forcing a surface model. It consistently improves the linear grid in the default, six-font, and extreme-zoom comparisons, and costs 24% more GPU time plus 10% more total storage on the normal workload. The modest quality gain suggests that the next useful test needs the full anisotropic second-moment tensor rather than higher isotropic polynomial order.
25. The full tensor confirms that hypothesis. Cross-covariance and separate axial spread barely change already-good minification, but reduce focused magnification error by roughly 2–3× because a quadratic cell can preserve edge orientation and distinguish line-like from corner-like energy. At 1.283 ms it is still about 6.8× faster than exact strips on ordinary text. It beats strips in five of six focused zoom cases; strips retain the only representation without a finite grid ceiling and win the 768 px `A` case.
26. Conservative interval bins prove that exact strip cost is partly avoidable search. They save 24% on ordinary DejaVu and 40% on Rubik Dirt with identical pixels, but the rough font remains two orders of magnitude slower than fixed-grid methods. One-dimensional locality cannot reject the many horizontally distinct features sharing the same y range.
27. Fewer texture instructions are not automatically faster. The packed full-moment grid is 8–9% slower at unchanged logical storage, showing that native normalized conversion and independent texture fetch scheduling beat explicit integer unpacking on the tested Renoir GPU.
28. Higher polynomial order helps minification but is not monotonic progress. The cubic grid is the best moment-family result on the six-font 8 px corpus, yet its unconstrained density rings around a resolved step and roughly doubles the quadratic grid's error at 768 px. Exact regional moments do not uniquely determine sub-cell topology; adding coefficients can amplify that ambiguity.
29. A global frequency basis is an unusually compact minification representation. Six bands beat the coverage pyramid's tiny-font aggregate with only 680 coefficient bytes per glyph and naturally filter affine footprints, but shader cost scales with retained modes and magnification exposes its hard bandwidth ceiling. It is a useful direct-energy point, not a replacement for original-curve rendering.
30. Low-rank factorization finds a better speed/quality point for axis-aligned minification. Eight separable components retain near-SAT cross-font quality at 0.203 ms, showing that glyph coverage matrices have substantial low-rank structure even for decorative and CJK outlines. The representation is less geometrically natural under rotation, where a parallelogram is not a Cartesian product of intervals.
31. Half-float is sufficient for these prefix factors at tiny and ordinary scales. It unexpectedly improves throughput by roughly 2× in addition to halving factor bytes, while corpus error moves by less than one tenth of an alpha level. Full-float prefix storage is not justified on the tested GPU.

## Practical selection

| Need | Best fit from this experiment | Main trade-off |
|---|---|---|
| Fast ordinary UI text | Bitmap or coverage pyramid | Bitmap has limited scaling; pyramid spends more VRAM |
| Fast, robust text below 10 px | Combined SDF + SAT | 2.3 MiB ordinary allocation |
| Memory-conscious analytic minification | Analytic Haar tree | More indirection and finite 256-cell detail |
| Low-memory direct area minification | Integrated area tree | Variable traversal and coarse-cell residual error |
| Higher-fidelity volumetric minification | Moment area tree | Extra node texture and linear residual can overshoot locally |
| Fixed-cost high-quality minification | Moment grid | Finite 64×64 magnification detail and up to 25 fetches |
| Sharper fixed-cost ordinary text | Moment edge grid | Single-plane assumption fails on corners at extreme zoom |
| Balanced fixed-cost moment reconstruction | Second-moment grid | Modest gain for one extra channel and more arithmetic |
| Best fixed-cost analytic grid | Full-moment grid | Two texture fetches per cell and finite 64×64 base detail |
| Best moment-grid tiny-text score | Cubic-moment grid | Three fetches per cell; cubic ringing at extreme zoom |
| Compact transform-friendly minification | Spectral glyph | 84-mode shader loop and poor magnification |
| Fast compact axis-aligned minification | Low-rank integral | Rank/64-cell ceiling and approximate rotated footprints |
| Best low-rank storage/throughput | Half low-rank integral | Same rank and transformed-footprint limits |
| Maximum tiny/extreme accuracy | Analytic scanline strips | Detailed outlines can create many strips |
| Faster exact original-curve integration | Interval-indexed strips | Extra index memory; rough outlines remain expensive |
| One sampled representation across minification and zoom | Combined SDF + SAT | Roughly 3× scalar-SDF VRAM |
| Best exact box-filtered sampled result on sans/CJK | Summed Area Table | Four fetches and 4.25 MiB ordinary allocation |
| Previous robust vector baseline | Tessellated mesh | Many triangles and per-glyph draws |
| Highest measured quality / atlas-free | Analytic scanline strips | Detailed outlines can create many strips |
| Highly detailed decorative outlines at ordinary size | Coverage pyramid or scale-aware LOD | Pyramid is memory-heavy; LOD's later analytic tier is expensive |

The strongest sampled default candidate remains combined SDF + SAT. Analytic
scanline strips are the leading all-scale candidate: they keep original curve
boundaries, outperform the mesh in the current accuracy tests, and avoid any
finite atlas resolution. Their pathological decorative-font cost is the main
remaining obstacle.

## Independent quality reference

The current oracle is independent of every GPU renderer. Fontdue rasterizes the
original TTF outline at 32× linear resolution and the test box-integrates those
samples onto the target pixel grid. A cropped 16× versus 32× convergence test
produces 0.0000 mean 8-bit alpha difference for the 8 px `S`. Magnification
uses 8× at 192 px and 4× at 384/768 px to bound test memory. Empty background
is excluded from the magnified edge metric.

This replaced adaptive bands as the oracle. The old reference favored methods
with related axial-coverage mathematics and produced several conclusions that
do not survive an independent comparison.

| Glyph | Size | Scalar | SDF+SAT | Cubic | Gradient | Mesh | Implicit | Strips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` | 192 px | 38.603 | 37.085 | 38.106 | 38.390 | 11.689 | 17.419 | **0.960** |
| `A` | 384 px | 43.283 | 40.720 | 41.565 | 41.169 | 10.114 | 19.334 | **1.538** |
| `A` | 768 px | 53.791 | 48.753 | 53.374 | 50.464 | 9.828 | 21.495 | **0.612** |
| `S` | 192 px | 38.159 | 36.627 | 37.325 | 37.353 | 17.751 | 27.895 | **14.222** |
| `S` | 384 px | 41.179 | 39.809 | 40.631 | 41.418 | 28.403 | 35.513 | **26.620** |
| `S` | 768 px | 67.610 | 66.226 | 67.827 | 69.431 | 49.689 | 49.854 | **42.660** |

The combined atlas improves scalar SDF in every case, partly because its SDF
region is `R32F` rather than `R16F`. Cubic and gradient reconstruction are not
consistent wins. Cached vector geometry is substantially more accurate at
magnification, especially on straight boundaries.

## Tiny-text benchmark

`cargo run --release -p text-render-lab --bin benchmark -- --tiny` uses the
same 9,280-instance workload at 8 px. LOD routes every instance to adaptive
analytic coverage.

| Renderer | GPU p50 | GPU p95 | VRAM | Draws |
|---|---:|---:|---:|---:|
| Bitmap atlas | 0.086 ms | 0.092 ms | 309.0 KiB | 1 |
| **Coverage pyramid** | **0.101 ms** | **0.124 ms** | **1,610.3 KiB** | **1** |
| Summed Area Table | 0.152 ms | 0.185 ms | 4,351.0 KiB | 1 |
| SDF atlas | 0.127 ms | 0.148 ms | 757.0 KiB | 1 |
| Adaptive bands | 2.786 ms | 2.838 ms | 154.5 KiB | 1 |
| **Scale-aware LOD** | **2.773 ms** | **2.831 ms** | **158.5 KiB** | **1** |
| Tessellated mesh | 0.746 ms | 0.763 ms | 388.0 KiB | 24 |
| Direct outline (2026-08-05) | 5.051 ms | 5.109 ms | 230.4 KiB | 1 |
| Scanline strips (2026-08-05) | 0.986 ms | 1.017 ms | 154.5 KiB | 24 |
| Strip cells (2026-08-05) | 2.235 ms | 2.306 ms | 495.5 KiB | 1 |

The small tier deliberately spends about 2.7 ms more than SDF on this dense
stress case. This reflects visual inspection: local stroke and edge errors are
noticeable even when a whole-frame mean-alpha score is small. The headless
regression therefore checks cropped glyph pixels and maximum local error,
rather than allowing the empty framebuffer to dilute the result.

The mesh skips all fringe indices when a glyph group contains only ≤10 px
instances, reducing this workload from 2.90 million to 958,240 triangles. It
remains slower and less accurate than the sampled coverage methods at this
scale, but no longer pays for collapsed zero-width fringe geometry.

The tiny quality test reports mean absolute alpha error and maximum local alpha
error inside a cropped glyph region against the 32× CPU reference:

| Size | Bitmap | SDF | SDF+SAT | Pyramid | SAT | Mesh | Implicit | Strips |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 px | 11.661/145 | 9.893/145 | 7.571/62 | 7.411/88 | 8.071/70 | 2.804/35 | 3.339/51 | **0.357/5** |
| 6 px | 13.038/103 | 10.350/91 | 10.337/63 | 12.212/91 | 11.850/90 | 3.600/40 | 5.875/45 | **0.562/5** |
| 8 px | 14.869/98 | 11.525/97 | 11.495/65 | 10.980/93 | 12.626/96 | 2.818/28 | 7.030/52 | **0.283/3** |
| 10 px | 13.862/106 | 13.038/103 | 11.692/65 | 11.854/87 | 12.600/82 | 3.346/37 | 7.785/58 | **0.731/8** |

The combined atlas sums to 41.095/255 versus the pyramid's 42.457/359 and
scalar SDF's 44.806/436. Mesh improves to 12.568/140; scanline strips improve
again to 1.933/21. On the dense 8 px workload strips cost 0.986 ms versus
mesh's 0.688 ms and the combined atlas's 0.176 ms in the current paired run.

### Multi-font 8 px result

The same cropped MAE/maximum metric now covers six structurally different
fonts rather than allowing the DejaVu `S` result to stand in for all outlines.

| Font / glyph | Bitmap | SDF | Pyramid | SAT | Mesh | Implicit | SDF+SAT | Strips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sans `S` | 14.869/98 | 11.525/97 | 10.980/93 | 12.626/96 | 2.818/28 | 7.030/52 | 11.495/65 | **0.283/3** |
| Serif italic `S` | 10.836/101 | 8.136/84 | 9.427/80 | 10.655/84 | 4.182/55 | 4.927/44 | 10.345/65 | **0.255/3** |
| Dancing Script `g` | 11.644/110 | 8.044/104 | 8.344/77 | 8.467/67 | 3.400/33 | 5.467/66 | 8.278/66 | **0.467/12** |
| Unifraktur `W` | 18.471/118 | 17.182/121 | 15.512/85 | 15.868/85 | 4.992/37 | 8.810/54 | 14.884/64 | **1.669/13** |
| Rubik Dirt `R` | 15.736/93 | 24.382/148 | 17.745/91 | 18.973/91 | **7.600/92** | 30.491/185 | 18.318/68 | 10.109/76 |
| IPA Gothic `語` | 28.569/127 | 27.340/150 | 25.729/109 | 21.500/72 | 6.472/41 | 15.417/77 | 20.431/64 | **0.882/6** |
| **Sum** | 100.126/647 | 96.610/704 | 87.739/535 | 88.088/495 | 29.464/286 | 72.142/478 | 83.751/392 | **13.664/113** |

Scanline strips win five of six mean-error cases and the aggregate by more than
2× over mesh; Rubik Dirt is the exception. Among sampled atlases, combined
SDF+SAT beats both scalar SDF and the coverage pyramid on aggregate MAE and
maximum error.

An ordinary 9,280-instance Dancing Script performance run supports the same
direction: coverage pyramid measures 0.234 ms p50, versus bitmap 0.248 ms, SDF
0.318 ms, mesh 2.163 ms, and adaptive bands 6.866 ms. Pyramid construction is
7.937 ms versus SDF's 127.344 ms for this outline set.

## Mixed-scale benchmark

`cargo run --release -p text-render-lab --bin benchmark -- --size-ladder`
uses 440 instances from 6 px through 1,024 px. LOD routes 132 instances to the
tiny analytic tier, 220 to SDF, and 88 to the large analytic tier.

| Renderer | GPU p50 | GPU p95 | VRAM | Draws |
|---|---:|---:|---:|---:|
| SDF atlas | 0.062 ms | 0.068 ms | 1,036.2 KiB | 1 |
| SDF + SAT atlas | 0.171 ms | 0.201 ms | 4,118.2 KiB | 1 |
| Coverage pyramid | 0.036 ms | 0.037 ms | 2,742.9 KiB | 1 |
| Summed Area Table | 0.148 ms | 0.153 ms | 4,118.2 KiB | 1 |
| Tessellated mesh | 0.173 ms | 0.189 ms | 476.3 KiB | 37 |
| Gradient SDF | 0.074 ms | 0.082 ms | 1,548.2 KiB | 1 |
| Adaptive bands | 0.785 ms | 0.796 ms | 66.1 KiB | 1 |
| **Scale-aware LOD** | **0.321 ms** | **0.329 ms** | **1,093.1 KiB** | **2** |
| Direct outline (2026-08-05) | 4.436 ms | 4.484 ms | 42.7 KiB | 1 |
| Outline BVH (2026-08-05) | 6.970 ms | 7.134 ms | 106.7 KiB | 1 |
| **Scanline strips (2026-08-05)** | **0.103 ms** | **0.104 ms** | **70.1 KiB** | **37** |
| Strip cells (2026-08-05) | 0.780 ms | 0.798 ms | 247.9 KiB | 1 |

The SDF-only row is fastest but remains finite-resolution at 256 px and 1,024
px. LOD is 2.5× faster than analytic-only rendering for this mixed workload,
while its >192 px instances are evaluated from original curves.

The mesh row is a distinct alternative for sparse, varied-size text. It still
constructs in only 2.059 ms, but its analytic fringe raises mixed GPU time to
0.173 ms and memory to 476.3 KiB. Dense repeated paragraphs reverse the
trade-off because every instance executes both fill and fringe triangles.

Against the independent CPU reference, mesh edge MAE is 9.828–11.689 for `A`
and 17.751–49.689 for `S`. Its 8 px corpus aggregate is 29.464/286, far better
than every atlas method. Scanline strips improve those ranges to 0.612–1.538
for `A`, 14.222–42.660 for `S`, and 13.664/113 for the tiny corpus.

## Quality and scalability evidence

`cargo test --workspace` creates no windows. It renders into an OpenGL pbuffer and reads pixels back.

The suite verifies:

1. Every renderer produces substantial coverage, opaque interiors, and partially covered antialiased edge pixels.
2. SDF output has coverage comparable to the bitmap baseline, guarding against truncated atlas generation or upload. Its unit tests prove subpixel outline changes affect the stored distance, which a thresholded bitmap source could lose.
3. Slug, CSAC, and adaptive bands preserve the transparent counter of a 300 px “O”.
4. CSAC alpha coverage stays within three mean 8-bit alpha levels of Slug; adaptive bands stay within one level.
5. Targeted 4 px and 4,096 px curve boundaries retain antialiasing; both newer analytic methods stay within one mean alpha level of Slug.
6. All renderers, including the curvature experiment, handle a complex Japanese `語` glyph from IPA Gothic TTF. The analytic output comparisons remain within three mean alpha levels.
7. LOD pixels exactly match adaptive analytic output in cropped glyph regions at 4, 6, 8, and 10 px, including partially covered AA pixels. It matches SDF at 192 px and adaptive output again at 256 px and 4,096 px.
8. The same routing checks cover Rubik Dirt, IPA Gothic, serif italic, script, and blackletter fonts.
9. Compound TrueType outlines are exercised with `Å`, and exact line/quadratic contour closure is unit-tested.
10. Gradient SDF preserves the counter of `O`; magnification diagnostics remain reported without asserting the formerly biased always-better claim.
11. Random-access strip-cell output stays within 0.1 mean alpha levels of geometry-driven strips on the non-overlapping size ladder, while using a single source-over glyph draw.
12. The implicit-quadrature renderer produces visible antialiased output across the size ladder and is scored against the same CPU oracle in the four-font 8 px/192 px comparison.
11. Coverage-pyramid tests use cropped MAE and maximum local error at 4, 6, 8, and 10 px, require aggregate improvement over bitmap and SDF, preserve `O`, and render complex CJK and rough decorative outlines.
12. Tessellated mesh tests run against an 8-sample pbuffer, preserve `O`, cover complex CJK and rough decorative outlines, and report tiny and magnified CPU-reference error.
13. Summed Area Table must improve aggregate maximum local error over the coverage pyramid, while preserving holes and rendering complex CJK and rough decorative outlines.
14. The 8 px corpus test covers six font styles. Coverage pyramid must beat bitmap and SDF on aggregate MAE and maximum error; Summed Area Table must beat SDF on both aggregates.
15. Implicit-quadratic geometry preserves holes, remains within a bounded magnified edge error, and must beat bitmap and scalar SDF on aggregate 8 px corpus MAE and maximum error.
16. A 16×/32× cropped convergence test validates the independent CPU oracle. Combined SDF+SAT must beat scalar SDF and the coverage pyramid on both four-size and six-font aggregate MAE/maximum error, and must improve scalar SDF in all six magnification cases.
17. Packed SDF+SAT must remain close to the R32F combined atlas on tiny, corpus, and magnification metrics; a unit test validates high/low prefix reconstruction.
18. Scanline strips preserve `O` counters, beat mesh aggregate MAE and maximum error across the six-font 8 px corpus, stay below 12/120 aggregate error across 4–10 px, and remain within five edge-alpha levels of mesh through 768 px. Monotonic splitting and strip merging have unit coverage.

At 192 px, the continuous-outline SDF differs from Slug by 0.964 mean 8-bit alpha levels within the tested glyph region. At extreme magnification, any finite single-channel SDF eventually exposes its bilinear sampling grid; Slug and CSAC instead continue evaluating the original font-unit curves without rebuilding scale-dependent resources.

## Decorative-outline stress result

The redistributable corpus in `test-fonts/` confirms a weakness of CSAC's fixed
4×4 grid. On the same Latin workload, Rubik Dirt expands from DejaVu Sans's 404
segments and 5.7 average cell candidates to 22,032 segments and 245.4 average
candidates, with a maximum of 1,111.

| Renderer | GPU p50 | GPU p95 | VRAM | Build |
|---|---:|---:|---:|---:|
| Bitmap | 0.162 ms | 0.165 ms | 309.0 KiB | 56.933 ms |
| Coverage pyramid | 0.180 ms | 0.208 ms | 2,975.7 KiB | 36.883 ms |
| SDF | 0.249 ms | 0.263 ms | 757.0 KiB | 243.131 ms |
| Summed Area Table | 0.441 ms | 0.495 ms | 4,351.0 KiB | 36.631 ms |
| Tessellated mesh | 13.256 ms | 13.367 ms | 2,366.7 KiB | 9.661 ms |
| Adaptive bands | 28.122 ms | 28.288 ms | 1,032.5 KiB | 17.179 ms |
| Slug bands | 63.078 ms | 63.633 ms | 1,047.5 KiB | 4.946 ms |
| Cell-seeded analytic | 162.055 ms | 162.994 ms | 1,219.5 KiB | 3.579 ms |
| Scale-aware LOD | 0.205 ms | 0.245 ms | 757.0 KiB | 246.193 ms |
| Scanline strips (2026-08-05) | 36.204 ms | 36.403 ms | 1,850.5 KiB | 20.488 ms |

This means the current grid reduces typical outline work but does not place a
useful upper bound on highly detailed glyphs. An adaptive subdivision or
hierarchy would be required before treating CSAC as robust for arbitrary
artistic fonts. Adaptive bands address that failure mode: on Rubik Dirt they
reduce GPU p50 from fixed Slug's 63.078 ms to 28.122 ms and CSAC's 162.055 ms,
while using 1,032.5 KiB. The remaining 28 ms cost confirms that direct analytic
coverage is still unsuitable as the default renderer for this pathological
9,280-instance workload. Mesh geometry also expands to 20.85 million submitted
triangles and 13.256 ms. Merged scanline geometry reduces its initial 41.3
million triangles / 110 ms to 12.8 million / 36.2 ms, but remains slower than
mesh for this font. The sampled coverage approaches remain fast: the
pyramid is 0.180 ms and also won the rough-font 8 px quality comparison.
Scale-aware LOD routes this 16 px workload entirely through SDF and measures 0.205 ms p50 with
757.0 KiB, while retaining the analytic fallback for later extreme scaling.

## Cell-axial coverage experiment

Cell-axial coverage tests a distinct analytic formulation: CSAC's 4×4
cell-center winding seeds and local curve lists are retained, while its
closest-point solve is replaced by horizontal and vertical pixel-winding
integrals. The representation stays compact and evaluates original TrueType
curves at every scale, but the fragment work is not competitive.

On the standard 9,280-instance workload it measured 16.387 ms GPU p50,
163.5 KiB VRAM, and a 0.937 ms build. Cell-seeded analytic coverage measured
15.749 ms and Slug bands measured 10.170 ms in the same run. Its whole-frame
alpha MAE against Slug is 4.305/255. This is retained as a measured negative
result: local candidate reduction does not recover the cost of solving and
integrating crossings along both pixel axes.

## Implicit quadratic geometry

The implicit-quadratic experiment leaves atlases behind. A cached triangle mesh
fills the outline formed by straight chords; one correction triangle per
TrueType quadratic evaluates `u² - v` in the fragment shader, and narrow line
strips handle straight-edge antialiasing. Original quadratic geometry is kept
at every scale, with no closest-point iteration or per-fragment curve list.

| Metric | Implicit quadratics | Tessellated mesh | Adaptive bands | Slug |
|---|---:|---:|---:|---:|
| GPU p50 | 2.504 ms | 1.700 ms | 3.613 ms | 10.156 ms |
| VRAM | 268.9 KiB | 388.0 KiB | 154.5 KiB | 159.5 KiB |
| Build | 1.395 ms | 1.597 ms | 1.125 ms | 1.308 ms |
| Draws | 120 | 24 | 1 | 1 |

This is a useful new trade-off rather than a universal winner. Against the CPU
reference, magnified `A` edge MAE is 17.419–21.495 and `S` is 27.895–49.854.
At 8 px, the six-font aggregate is 72.142/478 versus scalar SDF's 96.610/704,
but mesh is much better at 29.464/286. Rubik Dirt remains poor, showing that
overlapping correction geometry needs a more robust pass organization.

## Combined SDF + SAT atlas

The user-proposed combined atlas spatially packs an `R32F` distance field and
its coverage prefix table in one texture. Spatial packing replaced an initial
`RG32F` interleave: it avoids fetching the inactive channel and reduced the
ordinary GPU p50 from 2.236 ms to 0.641 ms. A coherent footprint branch executes
only SDF magnification or four-read SAT minification outside the 0.8–1.5 texel
transition band.

| Workload | GPU p50 | VRAM | Draws |
|---|---:|---:|---:|
| Dense 16 px | 0.641 ms | 2,302.0 KiB | 1 |
| Dense 8 px | 0.396 ms | 2,302.0 KiB | 1 |
| 6–1,024 px ladder | 0.171 ms | 4,118.2 KiB | 1 |

It is the best sampled quality result under the independent oracle: 41.095/255
on the four-size `S` test and 83.751/392 on the six-font corpus. It also improves
scalar SDF in all six magnification cases because the distance region is
`R32F`. Its main weakness is storage: roughly 3× scalar SDF on the ordinary
workload, while vector mesh remains substantially more accurate.

### Packed half-float result

`RGB16F` stores SDF, normalized prefix high component, and its low residual in
one texel. This lowers accounted ordinary VRAM from 2,302.0 to 1,788.5 KiB and
changes the six-font aggregate only from 83.751/392 to 83.760/392. The four tiny
`S` cases are bit-identical. Throughput is the rejection: normal p50 rises from
0.651 to 1.457 ms, tiny from 0.443 to 0.766 ms, and the mixed ladder from 0.227
to 0.344 ms. Drivers may also physically pad three-component formats, so the
accounted 22% saving is not guaranteed residency savings.

## Current limitations

1. The experiment focuses on glyph rendering. Its common layout layer maps Unicode characters to glyphs and advances but is not yet a full script shaper or bidi engine.
2. TrueType `glyf` lines, quadratics, holes, and compound outlines are analytic. CFF cubic input is accepted through documented eight-way quadratic subdivision, so CFF is not strictly resolution-independent.
3. Results cover one desktop OpenGL implementation. The shaders target GLSL 330 and `glow`; timer queries degrade to “unavailable” on contexts without elapsed-time query support.
4. VRAM figures are allocation accounting, because portable OpenGL does not expose authoritative per-resource physical residency.
