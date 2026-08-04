# Tessellated vector mesh

This atlas-free experiment converts each unique TTF outline into a cached Lyon
fill mesh at 0.25 font-unit tolerance. Layout preparation expands every glyph
instance into a compact transform buffer, then the GPU submits one indexed,
instanced draw per unique glyph. Hardware multisample rasterization covers
tiny edges. Above 10 px, a cached two-sided contour strip smoothly expands to
0.75 screen pixels and interpolates an analytic alpha fringe.

The representation has no texture sampling and fragment work is constant, but
repeated text still executes every triangle. It therefore favors modest
amounts of large or mixed-scale text rather than dense paragraphs. The fringe
improves magnification quality but roughly triples triangle execution, while
tiny coverage remains coarser than the analytic renderers. All-tiny glyph
groups skip the fringe index range entirely.
