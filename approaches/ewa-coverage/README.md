# EWA coverage

Glyphs are rasterized once at 192 px into a guarded R8 coverage atlas with a
complete mip pyramid. The fragment shader derives the local source-space pixel
ellipse from UV derivatives, chooses an isotropic mip level from its minor
axis, and applies eight Gaussian-weighted samples along the residual major
axis.

This is an average-energy technique rather than an outline threshold. Its work
is bounded independently of glyph complexity, and the local derivative
footprint naturally follows rotation, anisotropic scale, and perspective. It
remains limited by the finite raster source during strong magnification.

## Measured result

For a 9 px glyph rotated, stretched 3.8×, and compressed to 0.45×, edge MAE
against CPU 32× improved from coverage pyramid's 25.554 to 23.247; maximum
error rose from 83 to 92. Axis-aligned 8 px results were mixed or neutral, so
the method is retained specifically as an anisotropic filter.

Three DejaVu runs measured 0.072–0.080 ms median GPU time versus
0.069–0.070 ms for ordinary trilinear mip sampling, with identical 2,222.8
KiB storage. Rubik Dirt measured 0.087–0.094 ms versus 0.076–0.088 ms, again
with identical storage.
