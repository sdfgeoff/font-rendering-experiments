# Combined SDF + Summed Area Table atlas

This approach spatially packs two fields into one `R32F` texture allocation.
The left region is the continuous-outline signed distance field; the right
region is the two-dimensional prefix sum of coverage derived from that field.
This avoids fetching an unused channel on every lookup.

The fragment shader measures its source-texel footprint. Magnification and
near-native sampling use derivative-antialiased SDF reconstruction. Minified
text uses four green-channel reads to recover the rectangular average, with a
smooth transition from 0.8 to 1.5 source texels per screen pixel. Coherent
branches prevent the inactive reconstruction from executing outside that band.

Against the independent 32× CPU reference, the four-size `S` aggregate is
41.095 MAE / 255 maximum-error sum, versus the coverage pyramid's 42.457/359
and scalar SDF's 44.806/436. Across the six-font 8 px corpus it scores
83.751/392, versus the pyramid's 87.739/535 and scalar SDF's 96.610/704.

The normal 16 px workload measures 0.641 ms p50, 2,302 KiB, one draw, and a
46.698 ms build. The 8 px workload measures 0.396 ms; the mixed size ladder
measures 0.171 ms. The main cost is roughly 3× scalar-SDF VRAM.
