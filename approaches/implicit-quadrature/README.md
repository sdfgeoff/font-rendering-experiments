# Quadrature-prefiltered implicit curves

This boundary-focused experiment shares the chord fill and sparse implicit
quadratic correction geometry of `implicit-quadratic`. Instead of turning the
implicit value into alpha with one derivative-smoothed threshold, its curve
shader reconstructs the quadratic at a regular 4 by 4 set of subpixel
positions and averages the 16 inside tests.

It tests whether extra arithmetic confined to curve correction triangles can
buy useful antialiasing accuracy without an atlas, additional geometry, or
extra VRAM. The sampling idea is informed by Guenter and Tumblin's
[Quadrature Prefiltering for High Quality Antialiasing](https://www.microsoft.com/en-us/research/?p=151608),
although this prototype uses a simple box-filter quadrature rather than their
optimized filter tables.
