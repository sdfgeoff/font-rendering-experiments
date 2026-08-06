# Low-rank integral

This experiment factorizes an exact 64×64 glyph coverage field into eight
separable rank-one components. Each one-dimensional factor is prefix-integrated
before upload. A rectangular pixel-footprint integral is then the dot product
of x-prefix differences and y-prefix differences.

Eight ranks are packed into two `RGBA32F` texture arrays. Each glyph needs two
65-sample axes for every rank, or 4,160 bytes, instead of a full two-dimensional
floating-point prefix table. The fragment shader performs eight packed reads
regardless of outline complexity or footprint size.

The current transformed path integrates the axis-aligned UV bounding box of the
local pixel parallelogram. This is exact for front-facing axis-aligned text and
conservative under rotation or perspective.

## Result

Rank eight scores 8.956/89 aggregate MAE/maximum over the six-font 8 px corpus,
close to the full-moment grid's 7.453/82 and SAT's 7.431/76. It is notably
stable across styles: the complex IPA Gothic `語` scores 3.160/22 and Dancing
Script scores 0.600/9.

The standard dense 8 px workload measures 0.203 ms GPU p50, 955.0 KiB total
allocation, and 25.451 ms construction. The ordinary 16 px workload measures
0.474 ms and builds in 26.616 ms. Each unique glyph contributes 4,160 texture
bytes; the rest is primarily the common 96-byte transform/color instance
stream.

It is not an all-scale replacement. Focused 192–768 px edge MAE is
26.241–30.690, and a rotated 48 px `S` scores 15.226/66. The 64-sample factors
have finite detail, and using the UV bounding box of a rotated pixel
over-filters compared with integrating its actual parallelogram.
