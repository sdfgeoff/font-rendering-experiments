# Multi-channel signed distance field

This renderer assigns alternating cyan, magenta, and yellow masks to smooth
outline spans separated by sharp tangent discontinuities. Atlas construction
measures exact closest distance to the original TTF line and quadratic segments
for each active channel and applies one shared non-zero-winding sign.

The atlas stores `RGB8` at a 96 px design size with guarded glyph rectangles.
The fragment shader takes the median of one bilinearly filtered RGB sample and
uses derivatives for antialiasing. Median reconstruction lets different
channels carry the two edges meeting at a corner, avoiding the rounded-corner
failure of one scalar distance value while preserving one quad and one lookup.

This remains a finite sampled representation. Very small text loses energy,
and details closer than the atlas grid or distance range can still conflict.
The experiment uses no SAT, mip hierarchy, or scale-dependent technique
cutover.

Glyphs above four contours, 16 segments, or 16 detected corners use all three
channels for every edge. This conservative colouring avoids channel collisions
in rough and dense CJK outlines; it uses the global winding sign and nearest
unsigned distance without changing the atlas format, shader, or scale path.

## Measured result

Across repeated 40-frame DejaVu Sans runs, median GPU time was 0.188 ms versus
0.155 ms for scalar SDF, with 1,625.5 KiB versus 1,369.5 KiB of GPU resources.
At 384 px the maximum reference difference for `A` fell from 255 to 139 alpha
levels and for `M` from 255 to 151, although aggregate mean edge error for
`A/M/S` rose from 56.515 to 68.457.

Rubik Dirt exposes the limit of the compact format: its conservatively encoded
`R` measured 105.073 mean edge error at 192 px versus 54.236 from scalar
`R16F`. The experiment is therefore a corner-quality trade-off rather than an
unqualified replacement for scalar SDF.
