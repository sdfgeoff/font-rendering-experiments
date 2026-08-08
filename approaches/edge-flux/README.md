# Edge flux integration

This experiment computes average pixel energy directly from the original
directed outline. The fragment shader maps every line or quadratic segment into
the local derivative-defined unit pixel. Green's theorem reduces covered area
to the sum of `clamp(x + 0.5, 0, 1) dy` around the boundary. Roots against the
four pixel edges partition each quadratic into intervals whose polynomial flux
has a closed-form antiderivative.

The representation is two `RGBA32F` texels per outline segment and one quad per
glyph. It does not tessellate the interior, build a raster atlas, sample the
outline, or combine rendering modes. The local pixel basis is intended to make
affine transforms exact; perspective uses the standard derivative-local
approximation.

The direct winding integral is exact only when winding magnitude never exceeds
one. Overlapping same-direction contours are counted repeatedly: 8 px CPU-32x
edge MAE/max measured 1.179/22 for DejaVu `S`, 0.062/1 for Dancing Script `g`,
8.756/30 for Rubik Dirt `R`, and 41.170/238 for IPA Gothic `語`. The current
rotated path also has cancellation outliers (25.074/255 for a rotated 32 px
`S`). Three tiny DejaVu runs measured 5.569–5.574 ms and 873.5 KiB, versus
7.602–7.614 ms and 889.5 KiB for exact strips.
