# Spline area tree

This experiment treats the exact dyadic cell averages in the sparse analytic
area tree as coefficients of tensor-product linear B-splines. Each coefficient
has compact tent support. The fragment shader selects the two dyadic scales
around the pixel footprint and integrates every overlapping tent in closed
form, then blends between the two results.

Unlike the Haar renderer's point sample of bilinearly interpolated averages,
the spline query explicitly averages the reconstructed field over the whole
pixel footprint. Unlike a global Fourier or Legendre basis, a boundary only
affects nearby coefficients. The representation is one sparse energy hierarchy
at every scale and does not switch to an SDF or another renderer.

The current tree stops at 256 by 256 cells, so it deliberately retains a finite
magnification limit. Rotation and perspective use the axis-aligned glyph-space
bounding box of the local pixel derivatives rather than integrating the exact
parallelogram. Those limitations are measured rather than hidden.

## Result

The raw-coefficient hypothesis is rejected. On the 9,213-glyph DejaVu Sans
workload, the spline tree uses the same 33,720 nodes and 1,401.5 KiB as analytic
Haar, but renders in 3.137 ms GPU p50 rather than 0.902 ms. Reference MAE rises
from 13.036 to 38.725. Across four ordinary, script, rough, and CJK glyphs, its
8 px aggregate MAE is 37.382 versus Haar's 19.064; at 192 px it is 27.121
versus 6.079.

The reason is structural: exact cell averages are already box-filtered. Using
them directly as tent control coefficients convolves the glyph with another
low-pass kernel. Closed-form footprint integration is correct, but it exactly
integrates the wrong reconstruction. A future spline approach would need
native prefiltered coefficients; this implementation remains available as the
measured negative boundary.
