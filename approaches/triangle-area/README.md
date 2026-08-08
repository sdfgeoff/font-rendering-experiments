# Triangle area integration

This experiment turns each TTF glyph into a non-overlapping fill triangle mesh
once, then stores those triangle coordinates in an `RGBA32F` texture. A single
quad per glyph maps the screen pixel back to a local parallelogram. The fragment
shader clips that parallelogram against every potentially overlapping triangle
and divides their summed intersection area by pixel area.

Unlike ordinary mesh antialiasing, the result directly estimates average pixel
energy and works under affine rotation, shear, and anisotropic scale. Local
derivatives extend it to perspective. The initial implementation deliberately
uses a brute-force triangle list so measurement can establish whether a spatial
index is warranted.
