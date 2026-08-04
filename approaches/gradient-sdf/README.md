# Gradient-corrected SDF

This approach stores signed distance in `R16F` and encoded gradient direction
in a compact `R8` companion texture. Near an SDF boundary the gradient has unit
magnitude, so the shader reconstructs its x/y vector from the angle and
evaluates the nearest sample's local first-order Taylor plane.

The direction is generated analytically from the closest point on the source
TTF line or quadratic, rather than estimated from neighboring atlas texels.

The aim is to preserve more continuous-outline shape information between atlas
samples than scalar bilinear SDF interpolation. It remains one instanced draw
with two texture fetches and uses 1.5 times the scalar SDF texture memory. See
`RESULTS.md` for measured quality and performance.
