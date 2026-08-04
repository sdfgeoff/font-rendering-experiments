# Implicit quadratic triangles

This atlas-free experiment fills a glyph's straight-chord outline with a cached
triangle mesh, then corrects the area between each chord and its TrueType
quadratic using one implicit Bézier triangle. Interpolated coordinates satisfy
`u² - v = 0` exactly on the curve, so the fragment shader can antialias the
original quadratic without iterative root finding or a scale-dependent atlas.

Additive and subtractive correction passes handle curves that bow outside or
inside the chord fill. CFF cubics use the common eight-quadratic approximation.
The approach is intended to test whether sparse boundary fragments can combine
mesh-like throughput with analytic magnification quality.

The standard dense benchmark measures 2.504 ms p50, 268.9 KiB, and a 1.395 ms
build. That is about 4× faster than Slug and 1.4× faster than adaptive bands,
but slower than the simpler tessellated mesh because five passes per glyph
produce 120 draw calls. At 8 px its six-font aggregate MAE/max is 49.636/514,
slightly better than scalar SDF's 50.481/667. Magnified straight-edge MAE is
15.744–18.370, while the curved `S` remains weaker at 38.201–40.211.
