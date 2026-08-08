# Signed displacement field

Each atlas texel stores the full vector from the sample to the closest point on
the original TTF line or quadratic outline, plus ordinary signed distance for
a stable interpolated sign, in packed `RGB10`. Unlike a scalar SDF, the representation
retains the direction in which the boundary lies.

The fragment shader differentiates atlas position in screen x and y, forming a
local Jacobian that maps screen-pixel offsets into design-space offsets. The
stored vector supplies the local boundary normal; transforming that normal by
the transposed Jacobian gives the signed-distance gradient in screen space.
Dividing design distance by its length is exact for a straight edge under any
affine transform and locally approximates curved edges under perspective.

The atlas is still sampled at a fixed 96 px design size with a 12 px distance
range. Bilinear interpolation can therefore mix vectors belonging to different
nearest features, and very small text still loses average pixel energy.

## Measured result

Against a CPU 32× reference, mean edge error improved from scalar SDF's 17.614
to 7.677 under rotation and uniform scale, and from 18.083 to 9.227 under a
severe rotated anisotropic transform. Isolated worst pixels increased from
40 to 108 and 94 to 118 respectively because vector interpolation can cross a
nearest-feature discontinuity.

At 8 px, mean error improved for DejaVu Sans, Dancing Script, Rubik Dirt, and
IPA Gothic. At 192 px it improved for DejaVu and Rubik, was approximately even
for Dancing Script, and regressed for IPA Gothic. Three repeated DejaVu runs
measured 0.174–0.192 ms median GPU time and 1,759.0 KiB, versus
0.153–0.170 ms and 1,247.0 KiB for scalar SDF.
