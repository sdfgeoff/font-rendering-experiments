# Summed Area Table atlas

This experiment rasterizes glyph coverage at 192 px and uploads a two-
dimensional prefix sum in `R32F`. The fragment shader derives the source-space
pixel footprint, then evaluates its exact rectangular average with four
bilinearly sampled prefix values.

Unlike a mip pyramid, it handles arbitrary minification ratios directly. The
cost is four large floating-point texture reads and substantially higher VRAM.
Like all sampled coverage atlases, it remains finite-resolution when magnified.
