# Integrated area quadtree

This renderer uses the same analytically constructed boundary quadtree as the
Haar experiment, but answers a different question. Instead of reconstructing a
sampled image at two hierarchy levels, each fragment traverses cells intersected
by its derivative-sized source rectangle. Fully contained cells contribute
their stored energy immediately; only partially intersected boundary cells
descend. A finest-level partial cell assumes its integrated energy is uniform.

This directly approximates average pixel energy and avoids a dense atlas.
Traversal stops once a cell is at most half the pixel footprint on each axis,
using the cell's analytic average as a bounded-cost residual. On the release
8 px benchmark it uses 33,720 nodes and 1,279.0 KiB, scores 8.156 MAE against
the shared reference, and costs 1.360 ms. The SAT scores 14.296 MAE in
0.129 ms while using 4,963.5 KiB. On the normal 9,213-glyph workload the area
tree scores 6.797 MAE in 2.947 ms, versus the analytic Haar tree at
13.036/0.909 ms and SAT at 10.729/0.188 ms.

The result is font-dependent. Across the six-font tiny corpus the area tree's
aggregate MAE/maximum is 13.161/131, behind SAT at 7.431/76 but ahead of the
Haar reconstruction at 23.574/285. Direct integration is therefore a useful
memory/quality trade, not a universal SAT replacement.

The current 256×256 maximum tree depth limits extreme magnification. Adding
original-curve residuals to partial leaves is the next distinct experiment,
rather than silently combining this renderer with an SDF or bitmap tier.
