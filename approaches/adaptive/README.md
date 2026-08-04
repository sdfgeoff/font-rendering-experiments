# Adaptive analytic bands

This renderer retains Slug-style analytic axial coverage while choosing the
number of horizontal and vertical bands independently for each glyph.

1. It starts at 16 bands per axis and doubles until no band contains more than
   32 curves, with a 64-band cap to bound metadata growth.
2. Each band stores local `u16` segment indices; glyph metadata supplies the
   segment base used by the shader.
3. Repeated glyph instances remain 16 bytes, and all outline/acceleration data
   is stored once per unique glyph.
4. Ordinary fonts retain the 16-band representation. Detailed decorative
   outlines receive more bands, substantially reducing fragment-loop work.

The 64-band cap is deliberate: larger caps shortened candidate lists further
on Rubik Dirt but increased total GPU time and VRAM. Like the fixed-band Slug
renderer, this method evaluates the font-unit curves at render time and does
not regenerate scale-dependent textures.
