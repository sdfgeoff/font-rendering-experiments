# Signed displacement field

Each atlas texel stores the full vector from the sample to the closest point on
the original TTF line or quadratic outline, plus the non-zero-winding sign, in
`RGB16F`. Unlike a scalar SDF, the representation retains the direction in
which the boundary lies.

The fragment shader differentiates atlas position in screen x and y, forming a
local Jacobian that maps screen-pixel offsets into design-space offsets. Its
inverse maps the stored closest-boundary vector back into screen pixels. The
resulting vector length is a locally transform-correct screen-space distance
under rotation, nonuniform scale, and perspective.

The atlas is still sampled at a fixed 96 px design size with a 12 px distance
range. Bilinear interpolation can therefore mix vectors belonging to different
nearest features, and very small text still loses average pixel energy.
