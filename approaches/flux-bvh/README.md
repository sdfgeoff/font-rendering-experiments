# Flux BVH

This renderer bounds original outline edges in a stackless BVH. Each fragment
rejects subtrees outside its derivative-defined pixel and consumes a subtree
wholly to the right using its summed endpoint delta; only unresolved boundary
leaves execute the closed-form line/quadratic flux integral.

Nodes also store six boundary moments, so a subtree wholly inside the pixel
contributes its exact transformed Green-theorem integral without descending.
Before the exact straight-line specialization, the result matched full edge
flux exactly in the tested 8 px, 192 px, 768 px, and rotated cases. The line
path changes floating-point order by at most 0.020 measured MAE. On tiny Rubik
Dirt it measured 58.836 ms and 2,815.0 KiB
versus 144.984 ms and 1,439.0 KiB for linear edge iteration. On ordinary
DejaVu it measured 8.175 ms versus 5.534 ms, so the hierarchy is a dense-outline
specialist rather than a universal replacement.
