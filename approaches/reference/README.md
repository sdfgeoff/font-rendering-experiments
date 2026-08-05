# Supersampled outline reference

This renderer is the deliberately slow ground-truth path for the lab. It stores
the original TTF line and quadratic segments, submits one transformed bounding
quad per glyph, and evaluates non-zero winding at an 8×8 screen-space sample
grid for every covered pixel.

It uses the same glyph models, view/projection matrices, depth state, and colour
composition as the techniques under test. It does not use an atlas, distance
field, coverage approximation, or MSAA. Its timing is reported for context but
is not intended to be competitive.

The focused off-screen test also compiles a 32×32 variant and compares it with
an identical CPU outline sampler. Their mean alpha difference must remain below
0.05 and no pixel may differ by more than one 8-bit alpha level.
