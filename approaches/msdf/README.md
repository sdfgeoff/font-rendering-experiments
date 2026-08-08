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
