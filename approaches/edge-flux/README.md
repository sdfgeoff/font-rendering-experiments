# Edge flux integration

This experiment computes average pixel energy directly from the original
directed outline. The fragment shader maps every line or quadratic segment into
the local derivative-defined unit pixel. Green's theorem reduces covered area
to the sum of `clamp(x + 0.5, 0, 1) dy` around the boundary. Roots against the
four pixel edges partition each quadratic into intervals whose polynomial flux
has a closed-form antiderivative.

The representation is two `RGBA32F` texels per outline segment and one quad per
glyph. It does not tessellate the interior, build a raster atlas, sample the
outline, or combine rendering modes. Affine transforms are exact in the local
pixel basis and perspective uses the standard derivative-local approximation.
