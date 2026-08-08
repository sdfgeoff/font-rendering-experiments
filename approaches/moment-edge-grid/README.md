# Moment edge grid

This experiment interprets the analytic moment grid as local surface data
rather than a smooth density. A partial cell's vector from its center to its
covered centroid supplies an edge normal. Its stored coverage determines the
unique offset whose half-plane cuts the unit cell to the same area.

The projected area distribution of a square is a piecewise quadratic CDF. The
shader uses its closed-form inverse to recover the edge offset, then evaluates
the same CDF after mapping the pixel/cell intersection into local coordinates.
Thus every reconstructed cell preserves its exact stored energy while emitting
a sharp oriented edge; no distance field or curve evaluation is involved.

The representation and bounded 5×5 query are identical to the linear moment
grid. The experiment tests whether a BREP-like local surface reconstruction is
better than a volumetric linear density when both receive the same zeroth and
first moments. Cells containing corners, multiple edges, or symmetric details
cannot be represented by one half-plane and expose the model's limit.

On the release 8 px workload the half-plane reconstruction scores 6.071 MAE in
1.025 ms using 1,119.0 KiB, versus linear moment density at 6.472/0.507 ms and
the variable moment tree at 6.029/2.292 ms. On the normal workload it reaches
5.202 MAE in 1.896 ms, slightly improving the moment tree's 5.297 while using
36% less memory and about one third of its GPU time.

Across the six-font tiny corpus it scores 8.137/82 aggregate MAE/maximum,
remaining near SAT at 7.431/76 but slightly trailing linear density at
7.904/89 in mean error. At 192 px it improves linear moment-grid edge MAE for
both tested glyphs. At 768 px a single inferred plane fails around corners and
closely spaced features: the `A` case rises to 29.944 versus linear density at
16.902. Surface reconstruction is therefore strongest while cells contain one
locally straight boundary; density is the safer extreme-zoom residual.
