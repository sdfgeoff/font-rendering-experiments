# Interval-indexed exact strips

This experiment accelerates exact analytic strip integration without changing
the underlying representation. For each glyph, six levels of y bins store the
indices of strips intersecting an interval expanded by half a bin on each side.

The fragment shader selects a level from the pixel footprint. Because the
selected bin is at least as tall as that footprint, its expanded candidate
interval conservatively contains every strip that could overlap the pixel.
Only those candidates undergo the closed-form quadratic area calculation.

The same index is valid for axis-aligned, affine, and perspective paths. It
preserves the original TTF curves and has no atlas-resolution limit; its cost
depends on local outline complexity rather than every strip in the glyph.

## Measured result

On the 9,213-glyph DejaVu benchmark the index reduces exact-strip GPU p50 from
8.689 to 6.617 ms while storage rises from 889.5 to 921.5 KiB. At 8 px it
reduces 7.621 to 5.976 ms. Pixel output matches unindexed exact strips in the
axis-aligned corpus, a rotated CPU-reference test, and the perspective scene.

Rubik Dirt improves from 225.252 to 134.482 ms, but index duplication raises
storage from 2,585.5 to 3,521.5 KiB. Dense features sharing the same y range
remain a worst case, so this is a useful acceleration rather than a complete
solution to pathological strip complexity.
