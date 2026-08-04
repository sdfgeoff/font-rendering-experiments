# GPU text rendering results

Results captured on 2026-08-04. They are a point-in-time comparison on one GPU, not universal performance claims.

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

## Large-text benchmark

Command:

```sh
cargo run --release -p text-render-lab --bin benchmark
```

Configuration:

1. Font: DejaVu Sans TTF.
2. Workload: 40 Lorem Ipsum paragraphs, 9,280 input glyph instances and 7,840 visible glyph quads.
3. Target: windowless 1440×900 OpenGL pbuffer with 8 samples.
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
| Gradient SDF | 0.297 ms | 0.332 ms | 0.002 ms | 1,013.0 KiB | 1 | 15,680 |
| Curvature SDF | 0.356 ms | 0.381 ms | 0.002 ms | 1,013.0 KiB | 1 | 15,680 |
| Tessellated mesh | 1.716 ms | 1.806 ms | 0.004 ms | 388.0 KiB | 24 | 2,897,920 |
| Slug bands | 3.672 ms | 3.768 ms | 0.007 ms | 159.5 KiB | 1 | 15,680 |
| Cell-seeded analytic | 5.677 ms | 5.754 ms | 0.007 ms | 163.5 KiB | 1 | 15,680 |
| Adaptive bands | 3.652 ms | 3.719 ms | 0.006 ms | 154.5 KiB | 1 | 15,680 |
| **Scale-aware LOD** | **0.219 ms** | **0.249 ms** | **0.002 ms** | **757.0 KiB** | **1** | **15,680** |

One-time renderer construction is measured separately from frame submission:

| Renderer | One-time build |
|---|---:|
| Bitmap atlas | 30.428 ms |
| Coverage pyramid | 25.704 ms |
| Summed Area Table | 26.102 ms |
| SDF atlas | 42.949 ms |
| Gradient SDF | 43.152 ms |
| Curvature SDF | 42.455 ms |
| Tessellated mesh | 1.259 ms |
| Slug bands | 0.972 ms |
| Cell-seeded analytic | 1.016 ms |
| Adaptive bands | 0.809 ms |
| Scale-aware LOD | 42.156 ms |

The continuous SDF builder uses scanline winding and spatially binned distance
candidates. It does not run during `render()`, and layout changes containing
only already-seen glyphs do not rebuild it. Empty glyphs such as spaces are
tracked explicitly so they cannot invalidate the cache.

For this font subset, CSAC stores 404 unique segments, 384 cells, and 2,185 local indices. A fragment sees 5.7 candidate edges on average and 14 at worst.

## Interpretation

1. Bitmap and SDF remain much faster for ordinary 16 px text because their fragment shaders perform one filtered lookup. SDF is still tied to a finite sampling grid, but its samples now encode the continuous outline accurately.
2. Adaptive bands are the strongest single-representation scale-independent result. On the ordinary font they match fixed Slug's quality and speed while using slightly less VRAM; their advantage is larger on detailed outlines.
3. CSAC did not beat Slug: it is 55% slower at p50 and uses 2.5% more VRAM. Reducing the candidate list is not enough to offset exact closest-point cubic solving and cell-seed transport.
4. This negative result is useful: for original-curve rendering, Slug's axial coverage integral is a better primitive than exact signed distance on this GPU and workload. CSAC remains included so the failed trade-off can be inspected and reproduced.
5. Repeated instances are 16 bytes in all three analytic renderers. Their acceleration data is stored once per unique glyph, so the analytic VRAM advantage grows with repeated text.
6. Scale-aware LOD is the best balanced visual/runtime result: it matches SDF speed for ordinary text, accepts analytic cost where tiny SDF artifacts are most visible, and returns to original curves when extreme scaling exposes finite sampling.
7. Gradient SDF is a useful single-representation middle ground. It improves localized magnification error with a 55% ordinary-workload GPU cost and 34% more total accounted VRAM than scalar SDF.
8. Curvature reconstruction is not a useful extension: it is 20% slower than gradient SDF in the same run and increases edge error in all six magnification cases. A neighboring texel can refer to a different closest curve, so its direction difference is not a stable curvature estimate.
9. The coverage pyramid establishes a different useful frontier for small text: its 0.101 ms tiny-workload p50 is close to bitmap and faster than SDF, while its aggregate localized error and worst-pixel error beat both. Its 1.6 MiB ordinary atlas is the trade-off, and it is not intended for extreme magnification.
10. The tessellated mesh establishes an atlas-free, low-build-cost frontier. Unique geometry, fringe data, and 16-byte transforms need 388.0 KiB for the ordinary workload and build in 1.259 ms, but 2.90 million submitted triangles cost 1.716 ms. Eight-sample MSAA remains coarser than analytic coverage below 10 px; the fringe materially improves magnified edges.
11. Summed Area Table buys the best sampled result for some tiny glyphs without analytic curve evaluation. It remains fast in absolute terms, but four `R32F` fetches make it slower than SDF and its 4.25 MiB ordinary allocation is the largest atlas in the comparison. Across the diverse font corpus, the cheaper coverage pyramid is more robust overall.
12. Cubic SDF confirms that bilinear reconstruction contributes materially to magnification error. It improves all six tested zoom cases without adding atlas storage, but four filtered reads remain slower than the gradient atlas. Its strongest niche is curved outlines: it beats gradient SDF on `S` at 384 and 768 px, while gradient reconstruction remains better overall.

## Practical selection

| Need | Best fit from this experiment | Main trade-off |
|---|---|---|
| Fast ordinary UI text | Bitmap or coverage pyramid | Bitmap has limited scaling; pyramid spends more VRAM |
| Fast, robust text below 10 px | Coverage pyramid | Finite magnification resolution and 1.6 MiB ordinary allocation |
| Maximum tiny/extreme accuracy | Scale-aware LOD | Analytic tiers are much slower on dense text |
| One sampled representation with better zoom | Gradient SDF | 55% slower and 34% larger than scalar SDF in the ordinary run |
| Best exact box-filtered sampled result on sans/CJK | Summed Area Table | Four fetches and 4.25 MiB ordinary allocation |
| Atlas-free, very fast construction | Tessellated mesh | Many triangles; tiny MSAA coverage remains coarse |
| Highly detailed decorative outlines at ordinary size | Coverage pyramid or scale-aware LOD | Pyramid is memory-heavy; LOD's later analytic tier is expensive |

The strongest new default candidate is the coverage pyramid for applications
whose text stays below its 192 px source resolution. Scale-aware LOD remains
the general answer when the same glyphs must span a few pixels through larger
than the screen and exact curve fidelity matters more than worst-case frame
time.

## Gradient reconstruction result

The quality metric considers only pixels that differ or are partially covered,
so empty background cannot dilute edge errors. Values are mean absolute 8-bit
alpha error against adaptive analytic coverage.

| Glyph | Size | Scalar SDF | Gradient SDF | Improvement |
|---|---:|---:|---:|---:|
| Sharp `A` | 192 px | 20.593 | 18.780 | 8.8% |
| Sharp `A` | 384 px | 24.349 | 20.349 | 16.4% |
| Sharp `A` | 768 px | 28.570 | 22.776 | 20.3% |
| Curved `S` | 192 px | 19.630 | 18.790 | 4.3% |
| Curved `S` | 384 px | 21.530 | 20.740 | 3.7% |
| Curved `S` | 768 px | 28.698 | 26.626 | 7.2% |

The second-order experiment produced edge errors of 19.601, 22.522, and
24.211 for `A`, and 18.950, 20.845, and 26.780 for `S` at the same three
sizes. All six are worse than first-order gradient reconstruction, despite
using five direction fetches instead of one. It remains available to the
headless test and benchmark as a reproducible rejected direction.

At 16 px and 9,280 instances, gradient reconstruction measures 0.297 ms p50
versus scalar SDF's 0.191 ms. Its `R16F` plus `R8` textures use 1.5 times the
atlas storage; including identical instance buffers, totals are 1,013.0 versus
757.0 KiB.

## Cubic SDF reconstruction result

The cubic experiment retains scalar SDF's single `R16F` atlas. A separable
tridiagonal prefilter converts distance samples to B-spline coefficients, then
four hardware-bilinear fetches reconstruct the equivalent 4×4 cubic support.
Against adaptive analytic coverage, the paired headless measurements are:

| Glyph | Size | Scalar SDF | Cubic SDF | Gradient SDF |
|---|---:|---:|---:|---:|
| Sharp `A` | 192 px | 20.593 | 19.693 | **18.780** |
| Sharp `A` | 384 px | 24.349 | 22.403 | **20.349** |
| Sharp `A` | 768 px | 28.570 | 27.852 | **22.776** |
| Curved `S` | 192 px | 19.630 | 18.959 | **18.790** |
| Curved `S` | 384 px | 21.530 | **20.169** | 20.740 |
| Curved `S` | 768 px | 28.698 | **25.843** | 26.626 |

Every cubic result improves on bilinear scalar SDF. Gradient SDF remains better
on the sharp `A` and slightly better on the 192 px `S`; cubic reconstruction
wins the two larger curved cases without the gradient atlas's extra 256 KiB.

A paired 2026-08-05 ordinary-workload run measured scalar SDF at 0.562 ms p50,
cubic SDF at 0.955 ms, and gradient SDF at 0.706 ms. Cubic therefore cost 70%
more GPU time than scalar and 35% more than gradient in that run. It used the
same 757.0 KiB as scalar SDF and built in 47.255 ms versus scalar's 42.374 ms.
The absolute timings differ from the earlier table because the GPU was in a
different runtime state; the paired ratios are the relevant evidence.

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

The small tier deliberately spends about 2.7 ms more than SDF on this dense
stress case. This reflects visual inspection: local stroke and edge errors are
noticeable even when a whole-frame mean-alpha score is small. The headless
regression therefore checks cropped glyph pixels and maximum local error,
rather than allowing the empty framebuffer to dilute the result.

The mesh skips all fringe indices when a glyph group contains only ≤10 px
instances, reducing this workload from 2.90 million to 958,240 triangles. It
remains slower and less accurate than the sampled coverage methods at this
scale, but no longer pays for collapsed zero-width fringe geometry.

The tiny quality test now reports both mean absolute alpha error and maximum
local alpha error inside a cropped glyph region; this better reflects visible
stroke defects than a whole-frame average. Against adaptive analytic coverage,
the `S` results are:

| Size | Bitmap MAE/max | SDF MAE/max | Coverage pyramid MAE/max | SAT MAE/max |
|---:|---:|---:|---:|---:|
| 4 px | 7.500 / 195 | 5.732 / 195 | **2.286 / 37** | 2.518 / 56 |
| 6 px | 5.988 / 159 | **2.150 / 44** | 3.287 / 64 | 3.700 / 71 |
| 8 px | 10.889 / 149 | 4.394 / 110 | 4.293 / 81 | **2.808 / 46** |
| 10 px | 9.192 / 135 | 4.662 / 76 | 4.246 / 65 | **3.700 / 60** |

Across all four sizes, the pyramid's summed MAE is 14.112 versus SDF's 16.938,
and its summed worst-pixel error is 247 versus 425. SDF wins the 6 px case,
so this is not a blanket replacement; it does support the visual observation
that a localized metric is necessary and that prefiltered coverage is a
promising fast small-text representation.

Summed-area-table filtering lowers summed MAE again to 12.726 and summed maximum error
to 233. It wins at 8 and 10 px, while the pyramid and SDF retain individual
wins at 4 and 6 px respectively. This per-size disagreement is why the tests
retain the full vector of local measurements as well as aggregate assertions.

### Multi-font 8 px result

The same cropped MAE/maximum metric now covers six structurally different
fonts rather than allowing the DejaVu `S` result to stand in for all outlines.

| Font / glyph | Bitmap | SDF | Coverage pyramid | SAT | Mesh |
|---|---:|---:|---:|---:|---:|
| DejaVu Sans `S` | 10.889 / 149 | 4.394 / 110 | 4.293 / 81 | **2.808 / 46** | 10.899 / 78 |
| Serif italic `S` | 7.536 / 119 | 3.745 / 96 | **3.200 / 67** | 4.082 / 80 | 9.045 / 97 |
| Dancing Script `g` | 5.544 / 137 | 2.211 / 45 | **1.933 / 32** | 3.167 / 64 | 7.656 / 114 |
| Unifraktur `W` | 13.636 / 126 | 9.570 / 127 | **4.331 / 60** | 4.901 / 63 | 14.736 / 94 |
| Rubik Dirt `R` | 9.173 / 97 | 22.255 / 228 | **6.982 / 101** | 9.427 / 124 | 15.509 / 117 |
| IPA Gothic `語` | 11.812 / 186 | 8.306 / **61** | 7.958 / 95 | **6.729** / 92 | 21.521 / 136 |
| **Summed score** | 58.590 / 814 | 50.481 / 667 | **28.697 / 436** | 31.114 / 479 | 79.366 / 636 |

The pyramid wins mean error on four of six samples and both aggregate metrics.
Summed-area-table filtering wins mean error on sans and CJK, while SDF retains the best
single worst-pixel value for CJK. Rubik Dirt confirms that ordinary SDF can
fail badly on fine disconnected detail even at 8 px. These results are now
regression assertions, not documentation-only observations.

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
| Coverage pyramid | 0.036 ms | 0.037 ms | 2,742.9 KiB | 1 |
| Summed Area Table | 0.148 ms | 0.153 ms | 4,118.2 KiB | 1 |
| Tessellated mesh | 0.173 ms | 0.189 ms | 476.3 KiB | 37 |
| Gradient SDF | 0.074 ms | 0.082 ms | 1,548.2 KiB | 1 |
| Adaptive bands | 0.785 ms | 0.796 ms | 66.1 KiB | 1 |
| **Scale-aware LOD** | **0.321 ms** | **0.329 ms** | **1,093.1 KiB** | **2** |

The SDF-only row is fastest but remains finite-resolution at 256 px and 1,024
px. LOD is 2.5× faster than analytic-only rendering for this mixed workload,
while its >192 px instances are evaluated from original curves.

The mesh row is a distinct alternative for sparse, varied-size text. It still
constructs in only 2.059 ms, but its analytic fringe raises mixed GPU time to
0.173 ms and memory to 476.3 KiB. Dense repeated paragraphs reverse the
trade-off because every instance executes both fill and fringe triangles.

Before the fringe, magnified mesh edge MAE ranged from 39.451–45.689 across
the six `A`/`S` cases. With the scale-aware fringe it falls to 28.317–33.493
for `A` and 30.303–33.019 for `S`. Tiny results are unchanged because the
fringe width is zero through 10 px and the renderer retains 8-sample coverage.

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
10. Gradient SDF preserves the counter of `O` and must beat scalar SDF's localized edge error for sharp and curved glyphs at 192, 384, and 768 px.
11. Coverage-pyramid tests use cropped MAE and maximum local error at 4, 6, 8, and 10 px, require aggregate improvement over bitmap and SDF, preserve `O`, and render complex CJK and rough decorative outlines.
12. Tessellated mesh tests run against an 8-sample pbuffer, preserve `O`, and cover complex CJK and rough decorative outlines. Tiny and magnified edge diagnostics expose MSAA's coverage quantization instead of treating nonempty output as sufficient quality evidence.
13. Summed Area Table must improve both aggregate cropped MAE and aggregate maximum local error over the coverage pyramid, while preserving holes and rendering complex CJK and rough decorative outlines.
14. The 8 px corpus test covers six font styles. Coverage pyramid must beat bitmap and SDF on aggregate MAE and maximum error; Summed Area Table must beat SDF on both aggregates.
15. Implicit-quadratic geometry preserves holes, remains within a bounded magnified edge error, and must beat bitmap and scalar SDF on aggregate 8 px corpus MAE and maximum error.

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

This means the current grid reduces typical outline work but does not place a
useful upper bound on highly detailed glyphs. An adaptive subdivision or
hierarchy would be required before treating CSAC as robust for arbitrary
artistic fonts. Adaptive bands address that failure mode: on Rubik Dirt they
reduce GPU p50 from fixed Slug's 63.078 ms to 28.122 ms and CSAC's 162.055 ms,
while using 1,032.5 KiB. The remaining 28 ms cost confirms that direct analytic
coverage is still unsuitable as the default renderer for this pathological
9,280-instance workload. Mesh geometry also expands to 20.85 million submitted
triangles and 13.256 ms. The sampled coverage approaches remain fast: the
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

This is a useful new trade-off rather than a universal winner. Magnified `A`
edge MAE is 15.744–18.370, beating every sampled-distance and mesh result in
those cases. Magnified curved `S` edges score 38.201–40.211, worse than the
other magnification approaches. At 8 px, the six-font aggregate MAE/max is
49.636/514 versus scalar SDF's 50.481/667 and tessellated mesh's 79.365/636.
The rough Rubik Dirt case remains poor, showing that overlapping correction
geometry and heavy boundary detail need a more robust pass organization.

## Current limitations

1. The experiment focuses on glyph rendering. Its common layout layer maps Unicode characters to glyphs and advances but is not yet a full script shaper or bidi engine.
2. TrueType `glyf` lines, quadratics, holes, and compound outlines are analytic. CFF cubic input is accepted through documented eight-way quadratic subdivision, so CFF is not strictly resolution-independent.
3. Results cover one desktop OpenGL implementation. The shaders target GLSL 330 and `glow`; timer queries degrade to “unavailable” on contexts without elapsed-time query support.
4. VRAM figures are allocation accounting, because portable OpenGL does not expose authoritative per-resource physical residency.
