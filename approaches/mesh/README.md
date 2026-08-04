# Tessellated vector mesh

This atlas-free experiment converts each unique TTF outline into a cached Lyon
fill mesh at 0.25 font-unit tolerance. Layout preparation expands every glyph
instance into a compact transform buffer, then the GPU submits one indexed,
instanced draw per unique glyph. Hardware multisample rasterization provides
edge coverage.

The representation has no texture sampling and fragment work is constant, but
repeated text still executes every triangle. It therefore favors modest
amounts of large or mixed-scale text rather than dense paragraphs. Eight-sample
coverage also produces coarser alpha steps than the analytic renderers.
