# Event-integrated flux

This experiment computes the same original-curve Green-theorem pixel area as
Edge Flux, but reorganizes integration around the parameter intervals implied
by quadratic root events. The preimage of a pixel's horizontal or vertical slab
contains at most two intervals. Intersecting those intervals directly removes
the ten-element cut array, duplicate searches, insertion sort, and midpoint
classification from the original shader.

Intervals inside the pixel contribute the exact cubic integral of
`(x(t) + 0.5) y'(t)`. Intervals wholly to its right contribute only endpoint
`delta y`. The cubic integral is evaluated around each interval's midpoint,
avoiding the subtraction of two potentially large quartic antiderivatives.
This is an exact polynomial identity, not a sampled coverage estimate.
Straight edges use a separate kernel: clip once to the vertical pixel interval,
then integrate the resulting linear ramp as a trapezoid plus a full-height
region. That path needs no quadratic roots or near-horizontal slope tolerance.

The representation is unchanged: two `RGBA32F` texels per original segment,
one quad per glyph, ordinary premultiplied alpha, and no hierarchy or fixed
atlas resolution. Pixel coordinates use the full local derivative basis, so
affine transforms preserve the intended footprint; perspective still uses the
usual locally affine approximation. Near-linear polynomials use a small
pixel-space tolerance to avoid ill-conditioned quadratic roots.
Exactness here applies to lines and quadratic outlines. The shared outline
loader approximates each CFF cubic with eight quadratics, so cubic fonts retain
that additional, scale-dependent approximation.

Like the original directed-edge Flux renderer, this integrates signed winding.
It does not perform a Boolean union of overlapping same-direction contours.
All original segments are still visited, so complex outlines remain a possible
performance limit. Numerical equivalence and speed are experimental results,
not consequences of removing the sort alone.
