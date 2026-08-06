# Exact scanline-strip area

This experiment reuses the original-curve scanline-strip decomposition but
replaces the axis-aligned 4×4 point grid with closed-form box coverage. For each
pixel and relevant strip, the shader splits at curve/pixel-edge intersections
and integrates `x dy` along the quadratic boundaries.

The exact path applies when the projected font axes align with the framebuffer.
Rotation and perspective remain supported through the existing 4×4
screen-space fallback while a general footprint integral is investigated.

## Current result

On the release 1440×900 dense benchmark, the exact path costs 8.709 ms at 16 px
and 7.634 ms at 8 px, versus sampled scanline strips at 29.567 ms and 20.003 ms.
It uses the same 889.5 KiB and one draw. Against the matched CPU outline
sampler, cropped MAE falls from 1.94 to 0.13 at 8 px and from 0.99 to 0.04 at
48 px for DejaVu Sans `S`. The script and decorative cases show the same large
improvement; a 64× CPU comparison for an 8 px CJK glyph reports 0.48 MAE and a
maximum error of 3 alpha levels.
