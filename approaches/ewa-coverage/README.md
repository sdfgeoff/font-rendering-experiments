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
