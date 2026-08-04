# Coverage pyramid

This non-distance-field technique rasterizes glyph coverage at 192 px into an
`R8` atlas and generates a full mip pyramid once, during renderer construction.
The ordinary texture lookup uses screen-space derivatives to select and blend
prefiltered levels automatically. A -1 mip-level bias counters the excessive
softening measured with default trilinear selection.

A 32 texel transparent guard band prevents neighboring glyphs from bleeding
through the useful minification range. The technique is designed for tiny and
ordinary text: it is fast and preserves area coverage under minification, but
its finite source grid still becomes visible under extreme magnification.
