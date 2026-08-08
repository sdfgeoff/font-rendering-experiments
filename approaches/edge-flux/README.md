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

A scale-appropriate near-linear root threshold is important after mapping into
pixel coordinates. With that correction, 8 px CPU-32x edge MAE/max measured
0.429/2 for DejaVu `S`, 0.062/1 for Dancing Script `g`, 0.634/2 for Rubik Dirt
`R`, and 2.788/7 for IPA Gothic `語`; a rotated 32 px `S` measured 0.235/2.
Three tiny DejaVu runs measured 5.538–5.544 ms and 873.5 KiB, versus
7.597–7.601 ms and 889.5 KiB for exact strips. Rubik Dirt measured
144.649–144.862 ms versus 214.136–216.315 ms for exact strips.
