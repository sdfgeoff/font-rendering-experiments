# Moment area tree

This experiment extends the direct analytic area quadtree with the exact first
moments of coverage in every child cell. Each packed moment stores the covered
region's normalized centroid. Fully contained cells still contribute their
exact stored energy; when traversal reaches a footprint-relative cutoff or a
finest boundary leaf, the shader reconstructs a linear density whose area and
centroid match the original TTF outline inside that cell.

The linear residual is integrated over the pixel/cell intersection in closed
form. It tests whether two low-order volumetric moments can recover boundary
placement more accurately than treating aggregate cell energy as uniform,
without evaluating Bézier curves per fragment. The second `RGBA32UI` node
texture increases tree storage, while traversal depth and the one-quad-per-
glyph scene contract remain identical to the direct area-tree renderer.

On the 8 px DejaVu benchmark, first moments reduce MAE from the uniform
area-tree's 8.156 to 6.029. GPU time rises from 1.625 to 2.289 ms and storage
from 1,279.0 to 1,823.0 KiB. Across the six-font tiny corpus, the moment tree
scores 7.595/82 aggregate MAE/maximum, essentially matching the dense SAT's
7.431/76 while using 61% less memory. On the normal 9,213-glyph workload it
scores 5.297 MAE in 5.283 ms, versus exact strips at 5.825/8.734 ms and the
combined SDF+SAT at 6.376/0.216 ms.

This establishes first moments as useful compressed boundary information. The
remaining cost is the variable tree walk, and a linear density can still
overshoot locally before the contribution is clamped to its intersection area.
