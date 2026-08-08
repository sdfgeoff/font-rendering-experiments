# Affine coverage quadrature

This experiment stores glyph coverage in the same 192 px `R8` mip pyramid as
the coverage-pyramid baseline. The fragment shader maps the screen pixel's two
derivative vectors into atlas space and evaluates a fixed 4x4 midpoint rule
over that exact parallelogram. Each lookup uses a mip level sized for its
one-sixteenth sub-footprint.

The method targets average pixel energy under rotation, shear, anisotropic
scale, and locally affine perspective. It has constant work and the same atlas
memory as the coverage pyramid, but spends up to sixteen texture reads per
fragment.
