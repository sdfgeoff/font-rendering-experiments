# Analytic scanline strips

This experiment splits quadratic outlines at vertical extrema, then decomposes
the fill into horizontal strips bounded by one left and one right curve.
Adjacent intervals with identical boundaries are merged. The fragment shader
clips the strip to the pixel vertically and uses two-point Gauss-Legendre
quadrature over that exact interval; each sample integrates the horizontal
span analytically.

The current 3D implementation submits one quad per glyph and evaluates the
glyph's strip program with a 4×4 screen-space footprint. This avoids exposing
strip decomposition to blending, preserves overlapping coloured glyphs, and
supports arbitrary per-glyph model matrices with a shared view/projection.

On the DejaVu dense workload it measures 1.034 ms, 154.5 KiB, 24 draws, and
211,280 triangles, versus the tessellated mesh's 1.698 ms, 388 KiB, and
2,897,920 triangles. Its six-font 8 px CPU-reference aggregate is 13.664/113
MAE/maximum error versus mesh's 29.464/286. The mixed 6–1,024 px ladder costs
0.103 ms and 70.1 KiB.

The current weakness is pathological outline complexity. Rubik Dirt expands
to 12.8 million repeated strip triangles and costs 36.2 ms, although merging
reduced the initial 41.3 million / 110 ms result. Additive strip composition
can also overestimate coverage where separately positioned glyphs overlap at
partially covered edges.
