# Gradient-corrected SDF

This approach stores two half-float channels per atlas texel: signed distance
and encoded gradient direction. Near an SDF boundary the gradient has unit
magnitude, so the shader reconstructs its x/y vector from the angle and
evaluates the nearest sample's local first-order Taylor plane.

The direction is generated analytically from the closest point on the source
TTF line or quadratic, rather than estimated from neighboring atlas texels.

The aim is to preserve more continuous-outline shape information between atlas
samples than scalar bilinear SDF interpolation. It remains a single atlas, one
texture fetch, and one instanced draw, but uses twice the SDF texture memory.
See `RESULTS.md` for measured quality and performance.
