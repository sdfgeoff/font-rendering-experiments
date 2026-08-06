# Curve-residual area tree

This experiment separates a glyph into cheap stored interior energy and a
small analytic boundary residual. A sparse depth-six quadtree stores exact
covered area for every node. Fully contained nodes answer large pixel queries
immediately. A partial query descends only along the outline; at its deepest
boundary cells, the shader integrates the original line or quadratic strip
curves exactly over the remaining rectangle.

Unlike a fixed area grid, magnification does not expose the leaf resolution:
the leaves retain vector geometry rather than assuming uniform density. Unlike
direct outline rendering, minified pixels do not evaluate every curve because
most of their footprint is consumed as whole tree nodes. The current affine
path conservatively integrates the axis-aligned UV bounding box of a pixel;
exact parallelogram clipping remains future work.

Leaf nodes reuse the otherwise-unused 21-bit child-index field to address a
packed residual range. One `R32UI` stream contains those ranges followed by
local strip indices; a separate `RGBA32F` stream stores each unique original
strip once. This avoids a full metadata texture parallel to the node tree.

## Result

On the dense DejaVu Sans lorem workload, the depth-six prototype renders in
6.24 ms GPU p50 using 1,090.2 KiB. The depth-eight integrated area tree is
faster at 3.49 ms but uses 1,401.5 KiB and exposes its finite leaf model under
enough magnification. Direct exact strips take 8.68 ms and 889.5 KiB. At 8 px,
the three results are 2.80, 1.59, and 7.60 ms respectively. Construction is
14.5 ms versus 41.4 ms for the deeper area tree and 7.7 ms for direct strips.

The handoff is continuous and data-driven: when a tree cell is smaller than
half the pixel footprint, its stored energy is sufficient; otherwise traversal
continues to a curve leaf. Against the CPU sampled outline, DejaVu Sans `S` at
48 px scores 0.0405 MAE, equal to direct exact strips at the shown precision.
At 384 px the residual tree differs from direct strips by only 0.0022 MAE and
one alpha level. The same 48 px comparison on Dancing Script `g` differs by
0.0011 MAE and one level.

This is not a universal winner: its fragment traversal remains roughly 1.8x
slower than the pure stored-area tree in ordinary text, and the current
rotation/perspective path integrates a conservative UV rectangle rather than
the exact projected pixel parallelogram. It does demonstrate that a shallower,
smaller volumetric hierarchy can terminate in original vector geometry without
reintroducing a magnification ceiling.
