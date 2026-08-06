# Spectral glyph

This experiment represents covered glyph area as a short two-dimensional
Fourier series instead of a spatial atlas or an edge program. Exact area in a
64×64 grid is transformed once into low-frequency complex coefficients. The
representation stores 85 `RG32F` texels per unique glyph: DC plus 84 conjugate
half-plane modes through frequency six.

At render time the fragment shader reconstructs average pixel energy directly.
Each mode is multiplied by the exact sinc response of the two
derivative-derived pixel axes, so rotation, anisotropic scale, and local affine
perspective footprints naturally low-pass the same representation. Fragment
work is fixed and independent of TTF outline complexity.

The finite spectral bandwidth cannot reproduce arbitrarily magnified edges.
This is deliberately a test of whether a very compact global volumetric basis
is competitive for small and transformed text, not a claim of full resolution
independence.

## Result

The six-frequency representation scores 13.464/203 aggregate MAE/maximum on
the six-font 8 px corpus. This beats the 64×64 coverage pyramid's 26.920/289
and combined SDF+SAT's 12.756/228 on maximum error, while trailing the much
larger full-moment grid and SAT. DejaVu Sans alone scores 1.030/13 at 8 px.

On 9,213 ordinary instances it measures 2.429 ms GPU p50, 873.4 KiB total
allocation, and 19.093 ms construction. The coefficients themselves are only
680 bytes per unique glyph; most reported memory is the common 96-byte
transform/color instance stream. At 8 px, GPU p50 is 1.144 ms. A separable DFT
reduced construction from 129.295 to 16.805 ms without changing coefficients.

This is a compact minification technique, not an all-scale result. A rotated
48 px `S` scores 30.638/105 edge MAE/maximum against CPU32, and focused
384–768 px tests score 38.762–45.122 MAE. The sinc footprint filter correctly
filters the represented frequencies under rotation and perspective, but it
cannot invent edge frequencies absent from the six-band representation.
