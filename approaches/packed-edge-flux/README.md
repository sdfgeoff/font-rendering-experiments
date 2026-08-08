# Packed edge flux

This renderer quantizes each edge's six glyph-relative control-point
coordinates to ten bits and packs them with the curve flag into one `RG32UI`
texel. The shader reconstructs the original line or quadratic before applying
the same closed-form Green-theorem pixel-area integral as edge flux.
