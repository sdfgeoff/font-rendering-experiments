# Bilinear area integration

This experiment computes an analytic pixel-area integral of a **finite coverage
texture**, rather than testing original outline curves or taking a fixed number
of coverage samples. It shares the coverage-pyramid backend's 192 px R8 source
atlas, generated mip chain, and 32-texel transparent guard.

1. Fragment derivatives give the screen pixel's parallelogram in atlas space.
2. Select a mip where the footprint is between one and two texels across its
   widest axis. It normally intersects at most three bilinear cells per axis.
3. Clip the parallelogram against each intersected cell. Integrate the cell's
   bilinear polynomial `a + b*x + c*y + d*x*y` using the clipped polygon's area,
   first moments, and mixed `xy` moment.
4. Divide by the complete parallelogram area. Transparent support therefore
   contributes zero, rather than shrinking the normalization region.
5. Blend the integrals of adjacent mip levels to avoid hard LOD transitions.

This preserves the orientation of a rotated or sheared pixel footprint. A
perspective transform uses the locally affine derivative approximation, as do
the project's other derivative-based footprint renderers. Scene colour, depth,
glyph order, model matrices and camera matrices use the shared renderer path.
The new variant draws the atlas's transparent guard as well as the visible
glyph, plus a 0.75-screen-pixel expansion, so the area filter can contribute
beyond the original glyph rectangle even under extreme minification.

## Accuracy and costs

The integral is analytic **for the selected piecewise bilinear field**. The
original glyph has already been rasterized at 192 px; R8 quantization, mip
prefiltering and bilinear reconstruction remain approximations. Magnification
still blurs the source. Applying an area filter after mip prefiltering can also
soften small text more than direct integration of the original outline.

Mip selection stops at level four, whose support stays below the 32-texel guard,
to avoid incorporating neighboring glyphs from coarse shared atlas mips. Corner
fetches are also masked to the current glyph's padded allocation. A footprint
larger than the safe mip can span more than nine cells; those exceptional cells
are integrated explicitly. The loop range is restricted to the glyph allocation
while normalization retains the complete pixel area.

The shared atlas may repack existing glyphs when the layout introduces a new
glyph. Their position relative to the generated mip grid can then change, so
the same glyph can receive slightly different filtered coverage after repacking.
This mip-phase dependence is separate from neighboring-glyph bleeding; the
transparent guard prevents bleeding but does not guarantee identical coverage
under changes to atlas packing.

Each level normally visits at most nine cells, with convex-polygon clipping, four texel
fetches per nonempty cell and polynomial moments. Two levels are evaluated
through most mip transitions. This trades point-sampling error for arithmetic
and register cost; benchmarking must establish whether it is useful on a
particular GPU. It uses GLSL 330, ordinary 2D textures and instanced glyph quads,
without compute shaders, storage buffers or subgroup operations.

The CPU mathematical tests cover exact constant, linear and mixed-polynomial
integrals, both polygon orientations, clipping and transparent intersections.
