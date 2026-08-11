# Exact curved-trapezoid area

This experiment resolves the nonzero fill into non-overlapping curved
trapezoids. Each trapezoid spans a y interval and retains one original line or
quadratic curve on each side. For each pixel and relevant trapezoid, the shader
splits at curve/footprint-edge intersections and integrates `x dy` along the
boundaries in closed form. This is also an exact scanline-area integral: the
trapezoids are the filled spans obtained by pairing the ordered scanline
crossings during preprocessing.

Axis-aligned pixels use a compact rectangular integral. Rotation, non-uniform
scale, and affine shear use an exact parallelogram cross-section whose sides are
linear functions of font-space `y`. Perspective remains supported through the
existing 4×4 screen-space fallback while a projective footprint integral is
investigated.

## Current result

On the release 1440×900 dense benchmark, the exact path costs 8.702 ms at 16 px
and 7.663 ms at 8 px, versus sampled scanline strips at 24.965 ms and 15.485 ms.
The current compressed affine instance stream uses 767.0 KiB and one draw. Against the matched CPU outline
sampler, cropped MAE falls from 2.61 to 0.13 at 8 px and from 0.99 to 0.04 at
48 px for DejaVu Sans `S`. The script and decorative cases show the same large
improvement; a 64× CPU comparison for an 8 px CJK glyph reports 0.48 MAE and a
maximum error of 3 alpha levels.

A 0.37-radian rotated 48 px glyph measures 0.208 edge MAE and a maximum error
of one alpha level against the matched CPU32 affine reference, versus 5.024/22
for 4×4 sampled strips.

The renderer compiles separate compact box and transformed shader variants,
selecting once per draw. This preserves the 7.7 ms axis-aligned path while
adding about 3 ms of one-time shader construction and no atlas or geometry
memory.
