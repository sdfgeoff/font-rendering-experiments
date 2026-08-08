# Packed edge flux

This renderer quantizes each edge's six glyph-relative control-point
coordinates to ten bits and packs them with the curve flag into one `RG32UI`
texel. The shader reconstructs the original line or quadratic before applying
the same closed-form Green-theorem pixel-area integral as edge flux.

At 8 px, CPU-32x edge MAE ranged from 0.312 to 2.692 over the four-font sample;
a rotated 32 px `S` measured 0.713/3. Quantization is more apparent at 192 px
(4.756/19) and 768 px (17.713/87). Tiny Rubik Dirt used 1,033.5 KiB rather than
1,561.5 KiB for full-float edge flux, but measured about 151.2 ms rather than
144.5 ms because integer decoding outweighed the saved bandwidth. Short texture
rows use their exact width rather than padding every glyph set to 1,024 texels.
