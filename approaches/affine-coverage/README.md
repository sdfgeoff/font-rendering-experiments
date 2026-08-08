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

On a rotated 3.8x by 0.45x 9 px DejaVu `S`, CPU-32x edge MAE/max measured
12.630/83, compared with 23.247/92 for EWA and 25.554/83 for the plain coverage
pyramid. Across four axis-aligned 8 px test fonts it also reduced mean error in
every case. Three tiny-text benchmark runs measured 0.188–0.204 ms median GPU
time and 2,222.8 KiB, versus 0.045 ms for the same atlas with ordinary pyramid
sampling.
