# Packed full-moment grid

This experiment preserves the complete six-channel full-moment reconstruction
but packs pairs of 8-bit values into the components of one `RGB16UI` texture.
The shader unpacks area, centroid, `xx`, `yy`, and `xy` after one integer fetch
per cell instead of fetching two `RGB8` textures.

The logical payload remains six bytes per cell and the reconstructed values are
bit-identical to the two-texture version. This tests whether one texture lookup
outweighs integer unpacking and any hardware-specific three-component texture
storage behaviour.

## Measured result

The packed and two-texture variants produce bit-identical pixels and both
account for 1,625.5 KiB on the 9,213-glyph workload. Packing regresses GPU p50
from 1.276 to 1.377 ms normally and from 0.656 to 0.717 ms at 8 px. On the
tested Renoir GPU, integer shifts and normalization cost more than the removed
texture instruction, so this encoding is retained as a negative result.
