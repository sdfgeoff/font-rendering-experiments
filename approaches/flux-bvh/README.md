# Flux BVH

This renderer bounds original outline edges in a stackless BVH. Each fragment
rejects subtrees outside its derivative-defined pixel and consumes a subtree
wholly to the right using its summed endpoint delta; only unresolved boundary
leaves execute the closed-form line/quadratic flux integral.

Nodes also store six boundary moments, so a subtree wholly inside the pixel
contributes its exact transformed Green-theorem integral without descending.
The result matches full edge flux exactly in the tested 8 px, 192 px, 768 px,
and rotated cases. On tiny Rubik Dirt it measured 68.621 ms and 2,937.5 KiB
versus 144.988 ms and 1,561.5 KiB for linear edge iteration. On ordinary
DejaVu it measured 7.922 ms versus 5.536 ms, so the hierarchy is a dense-outline
specialist rather than a universal replacement.
