# Flux BVH

This renderer bounds original outline edges in a stackless BVH. Each fragment
rejects subtrees outside its derivative-defined pixel and consumes a subtree
wholly to the right using its summed endpoint delta; only unresolved boundary
leaves execute the closed-form line/quadratic flux integral.
