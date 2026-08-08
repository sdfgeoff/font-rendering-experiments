# Triangle area integration

This experiment turns each TTF glyph into a non-overlapping fill triangle mesh
once, then stores those triangle coordinates in an `RGBA32F` texture. A single
quad per glyph maps the screen pixel back to a local parallelogram. The fragment
shader traverses a stackless BVH, consumes fully enclosed nodes by their stored
area, clips boundary triangles against that parallelogram, and divides their
summed intersection area by pixel area.

Unlike ordinary mesh antialiasing, the result directly estimates average pixel
energy and works under affine rotation, shear, and anisotropic scale. Local
derivatives extend it to perspective. The initial implementation deliberately
used a brute-force triangle list; measurement justified the spatial index. The
resulting BVH preserves excellent accuracy but remains
expensive: four 8 px fonts measured 0.125–2.808 CPU-32x edge MAE, while a
rotated 32 px `S` measured 0.409. Tiny DejaVu text took 39.280–39.328 ms and
1,007.0 KiB, versus 7.598 ms and 767.0 KiB for exact scanline strips after
compressing the common affine glyph-instance stream.
